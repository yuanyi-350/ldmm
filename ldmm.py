from __future__ import annotations

import numpy as np
import torch
from einops import rearrange
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class LDMM:
    def __init__(self, patch_size=10, mu_bar=0.5, lambda_reg=0.2, max_iter=5, k_neighbors=50):
        self.patch_size = patch_size
        self.mu_bar = mu_bar
        self.lambda_reg = lambda_reg
        self.max_iter = max_iter
        self.k_neighbors = k_neighbors
    
    def _make_unfold_fold(self, H: int, W: int, p: int, stride: int, device: torch.device):
        unfold = torch.nn.Unfold(kernel_size=p, stride=stride).to(device)
        fold = torch.nn.Fold(output_size=(H, W), kernel_size=p, stride=stride).to(device)
        return unfold, fold

    def _ptp_diag(self, H: int, W: int, p: int, stride: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        Compute diag(P^T P) as overlap counts per pixel; same for all channels.
        """
        unfold, fold = self._make_unfold_fold(H, W, p, stride, device)
        ones = torch.ones((1, 1, H, W), device=device, dtype=dtype)
        patches = unfold(ones)                      # (1, p*p, N)
        ptp = fold(torch.ones_like(patches))[0, 0]  # (H, W)
        return ptp.clamp_min(1.0)

    def _P(self, f: torch.Tensor, unfold: torch.nn.Unfold) -> torch.Tensor:
        """
        P(f): (B,C,H,W) -> (B,N,D), where D=p*p*C
        """
        patches = unfold(f)                          # (B, D, N)
        return rearrange(patches, "b d n -> b n d")  # (B, N, D)

    def _PT(self, patches_bnd: torch.Tensor, fold: torch.nn.Fold) -> torch.Tensor:
        """
        P^T: (B,N,D) -> (B,C,H,W)
        """
        x = rearrange(patches_bnd, "b n d -> b d n")  # (B, D, N)
        return fold(x)

    @torch.no_grad()
    def _build_W_from_patches(self, patches_nd: torch.Tensor) -> sp.csr_matrix:
        device = patches_nd.device
        N = patches_nd.shape[0]

        k_needed = self.k_neighbors + 1
        chunk_size = 2000
        
        nn_dist2_list = []
        nn_idx_list = []
        
        for i in range(0, N, chunk_size):
            end = min(i + chunk_size, N)
            chunk = patches_nd[i:end]
            
            dist2_chunk = torch.cdist(chunk, patches_nd, p=2) ** 2
            dist2_topk, idx_topk = torch.topk(dist2_chunk, k=k_needed, largest=False)
            
            nn_dist2_list.append(dist2_topk)
            nn_idx_list.append(idx_topk)
            
        nn_dist2 = torch.cat(nn_dist2_list, dim=0)  # (N, k_needed)
        nn_idx = torch.cat(nn_idx_list, dim=0)      # (N, k_needed)
        
        nn_dist = torch.sqrt(nn_dist2.clamp_min(0.0))
        sigma_idx = min(20, nn_dist.shape[1] - 1)
        sigma = nn_dist[:, sigma_idx].clamp_min(1e-12)  # (N,)

        k_eff = min(self.k_neighbors, nn_idx.shape[1])
        neigh = nn_idx[:, :k_eff]     # (N, k_eff)
        picked_dist2 = nn_dist2[:, :k_eff]
            
        denom = (sigma ** 2).unsqueeze(1)
        w = torch.exp(-picked_dist2 / denom)  # (N, k_eff)

        rows = torch.arange(N, device=device).unsqueeze(1).expand(N, k_eff)
        
        rows_np = rows.reshape(-1).cpu().numpy()
        cols_np = neigh.reshape(-1).cpu().numpy()
        data_np = w.reshape(-1).cpu().numpy()

        W = sp.coo_matrix((data_np, (rows_np, cols_np)), shape=(N, N)).tocsr()
        W.eliminate_zeros()
        return W

    def _laplacian_from_W(self, W: sp.csr_matrix) -> sp.csr_matrix:
        """
        L = D - W, D_ii = sum_j w_ij
        """
        deg = np.asarray(W.sum(axis=1)).reshape(-1)
        return (sp.diags(deg) - W).tocsr()

    def _solve_U(self, L: sp.csr_matrix, W: sp.csr_matrix, V_nd: torch.Tensor) -> torch.Tensor:
        """
        Solve (L + mu_bar * W) U = mu_bar * W * V.
        """
        A = (L + self.mu_bar * W).tocsr()
        B = (self.mu_bar * W).dot(V_nd.detach().cpu().numpy())  # (N,D)
        
        _, D = B.shape
        U_np = np.zeros_like(B)
        
        for d_idx in range(D):
            u_col, _ = spla.gmres(A, B[:, d_idx], rtol=1e-5, maxiter=200)
            U_np[:, d_idx] = u_col
            
        return torch.from_numpy(U_np).to(V_nd.device, V_nd.dtype)

    def _update_f_denoise(
        self,
        y: torch.Tensor,
        U_bnd: torch.Tensor,
        d_bnd: torch.Tensor,
        fold: torch.nn.Fold,
        ptp_diag: torch.Tensor,
    ) -> torch.Tensor:
        """
        f^{n+1} = (lambda I + mu_bar P^T P)^{-1} (lambda y + mu_bar P^T(U + d))
        Note: denom is per-pixel; same for all channels.
        """
        rhs = self.lambda_reg * y + self.mu_bar * self._PT(U_bnd + d_bnd, fold)
        denom = (self.lambda_reg + self.mu_bar * ptp_diag)[None, None, :, :]
        return rhs / denom

    def run(self, y: torch.Tensor) -> torch.Tensor:
        """
        Main loop 
        Args:
            y: (B,C,H,W) noisy images
        Returns:
            f: (B,C,H,W) restored
        """
        assert y.ndim == 4
        B, _, H, W = y.shape

        device = y.device
        dtype = y.dtype
        p = self.patch_size
        
        unfold, fold = self._make_unfold_fold(H, W, p, 1, device)
        ptp_diag = self._ptp_diag(H, W, p, 1, device, dtype)

        # Init: f^0 = y, d^0 = 0 in patch domain
        f = y.clone()
        patches = self._P(f, unfold)  # (B,N,D)
        _, N, D = patches.shape
        d = torch.zeros((B, N, D), device=device, dtype=dtype)

        for it in range(int(self.max_iter)):
            print(f"--- Iteration {it + 1}/{self.max_iter} ---")
            patches = self._P(f, unfold)  # P(f^n)
            U_list = []

            for b in range(B):
                Wmat = self._build_W_from_patches(patches[b])
                L = self._laplacian_from_W(Wmat)
                V = patches[b] - d[b]
                U = self._solve_U(L, Wmat, V)
                U_list.append(U)

            U = torch.stack(U_list, dim=0)  # (B,N,D)
            f = self._update_f_denoise(y, U, d, fold, ptp_diag)
            d = d + U - self._P(f, unfold)
        return f