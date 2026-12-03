# Pentru OS: capătul înmulțirilor pe 8 biți cu citirile pornite înainte (C-169 S7) — rândul `--pas-q8-pf` (Cyber-GPU, sesiunea 349, 3 dec 2026)

**Ce e.** Cele patru programe de înmulțire ale pasului pe 8 biți (`mm_s8_v9n_nt_rs`, `_res`, `_geluf`, `_gelu`; 144 de lansări
pe pas, ~22,3 ms în os-561) își scriu rezultatul în 16 bucăți. Azi, la fiecare bucată, firele așteaptă din memoria plăcii
valorile capătului (`bias`, `res` sau `u`) abia după ce au pus bucata în memoria comună — 16 așteptări una după alta. Variantele
`_pf` pornesc citirile bucății următoare înainte de lucrul bucății curente (aceeași idee ca `--pas-coada-pf` din os-516, care pe
f16 a dat −96 µs pe lansare la GELU' și −26 µs la reziduu). **Aceeași aritmetică, aceleași valori → aceiași biți.**
Plan + predicții: `docs/C-169_PAS_8BITI_PLAN.md` §48 (scrise înainte de cod, commit `6a84620`), rezultatul în cloud §49.

**Cum se leagă (doar adăugare, cel mai simplu din tot șirul):** programele `_pf` au **aceleași** câmpuri ca cele de azi
(aceleași argumente, bloc, grilă, memorie partajată, 128 de registre). Deci:
1. Încărcați codul `_pf` la adrese aliniate la 256 (sau chiar la adresele de azi):
   `nvidia_ga104::mm_s8_v9::{V9N_NT_RS_PF, V9N_NT_RS_RES_PF, V9N_NT_RS_GELUF_PF, V9N_NT_RS_GELU_PF}` (`PF_PROGRAMS`, în ordinea
   `rs`, `rs_res`, `rs_geluf`, `rs_gelu`; `pf_of(&program_de_azi)` dă geamănul).
2. Dați adresele lor în `q8_train::Q8Programs` (`rs`, `rs_res`, `rs_geluf`, `rs_gelu`) — orice `finish*` de azi (`finish_cols_t_v3`,
   `finish_rows_cm`, `finish_dy_cm`) le folosește fără altă schimbare. La #513 lot 2 și 6 zona diferă de cea de azi **doar în
   octetul adresei programului din cele 144 de QMD-uri ale produselor** (CALCUL, T365b).
3. Profilul: numele din lista de tipuri rămân cele de azi; dacă e ușor, eticheta `_pf` în profil ajută la citire.

Propunere de opțiune: `--pas-q8-pf` (doar cu `--pas-q8`; se combină cu `-v3`, `-rcm`, `-dy`).

**Rândurile, în aceeași pornire, alternate (martorul întâi), lot 6, date reale:** martor `--pas-q8` de azi / același rând +
`--pas-q8-pf` / martorul din nou. Fără grabă: după `--pas-q8-rcm` și `--pas-q8-dy` (sau în aceeași pornire, câte un rând nou
între martori).

**Ce aștept (scris înainte, §48):** aceleași 10 pierderi și norme ca martorul (G7, sigur 90 %); în profil `_gelu` 3,59 → 2,4–3,0 ms,
`_res` 3,05 → 2,1–2,7, `mm_s8_v9n_nt_rs` 11,85 → 10,7–11,55 (după listare aștept un câștig mic, ~11,5 ms: acolo doar `bias`-ul
lui qkv mai aștepta), `_geluf` 3,81 → 3,6–3,78; pasul **−1,0…−3,0 ms** față de martor (G6, sigur 35 %). Regula: ≥ 0,8 ms cu aceleași
numere → implicit sub `--pas-q8`; 0,3–0,8 → opțiune; sub 0,3 → nu intră.

**Nou pentru placă:** cele 4 programe `_pf` (nerulate): `mm_s8_v9n_nt_rs_pf` 18 992 B SHA-256 `bdcceab2…192d55d`,
`_res_pf` 19 280 B `4e9c9abb…dcdc4de28`, `_geluf_pf` 39 760 B `3831b6e8…2e16e3a5`, `_gelu_pf` 37 152 B `761c5d1f…62f02961a0`;
aceeași instrucțiune `imma`, aceleași citiri, doar în altă ordine. Nicio scriere în registrele plăcii, niciun firmware, nicio
memorie nouă.
