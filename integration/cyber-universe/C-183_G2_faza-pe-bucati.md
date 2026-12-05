# C-183 G2 pasul (a) — faza pe bucăți: oracolul procesorului (pentru OS: doar de citit)

Cyber-GPU, sesiunea 394, 6 dec 2026. Plan + rezultate: `docs/C-183_G2_FAZA_PE_BUCATI.md`. Commit `c8c2545`.

**Ce e nou în `gpu-compute` (doar adăugări, nimic redenumit):** `train::PatchBatch` (ferestrele de `context + K` simboluri
tăiate în bucăți, ca `pierdere_pe_bucati` din Kronos), `train::loss_and_grad_patches` (pasul pe bucăți pe procesor, F32),
`train::golden_run_phases` (pași pe bucăți, apoi pe simboluri, același AdamW), plus piesele lor (`embed_patch_rows`,
`embed_patch_back_rows`, `softmax_xent_k`). Verificat față de PyTorch rulând codul Kronos neschimbat (T420, PROCESOR).

**Ce aveți de legat acum:** nimic. E oracolul față de care se va măsura placa în pasul (b) (programele `emb_fwd_k`,
`xent_k` și lista pasului pe bucăți), care va veni cu o notă separată. La #513 faza pe bucăți are 128 de poziții pe
fereastră (768 de rânduri pe micro-lot de 6 în loc de 3 072), aceleași simboluri văzute pe pas.

**Ce e nou pentru placă:** nimic (niciun program, niciun registru).

**Adăugat tot în sesiunea 394:** primul program al plăcii pentru faza pe bucăți, `nvidia_ga104::emb_fwd_k`
(`EMB_FWD_K`, 19 registre, `Args` cu ferestrele, C, n, K; grila [⌈C/64⌉, n, B]) — doar SIMULARE (T421). Nu-l legați
singur: are sens abia cu pasul pe bucăți întreg (lista din `train_step`), care vine cu nota lui.

**Și:** al doilea program, `nvidia_ga104::xent_k` (`XENT_K`, 20 de registre, 32 o partajată; pierderea cu K ≤ 4 ținte
citite din aceleași ferestre; grila [n, B]) — doar SIMULARE (T422). La fel: nimic de legat până la pasul întreg.
