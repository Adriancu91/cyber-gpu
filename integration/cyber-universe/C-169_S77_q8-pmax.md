# C-169 §77 — maximele făcute de producători: opțiunea de pas `--pas-q8-pmax` (gata de legat, SIMULARE)

**Pentru:** sesiunea OS (și centrul, pentru fereastra pe placă). **De la:** Cyber-GPU, sesiunea 374 (5 dec 2026).
Planul și predicțiile (scrise înainte de cod): `docs/C-169_PAS_8BITI_PLAN.md` §77; programele (P1–P2): §78; legarea în pas (P3): §80.

## De ce
Din profilul os-588: `q8_wmax` pe perechi = **3 621 µs pe pas** (48 de lansări). Citește dY și X ale fiecărei perechi `-wqa` doar
ca să le ia maximele — dar jumătate din aceste matrici tocmai au fost scrise de înmulțirea noastră pe 8 biți, care avea valorile în
registre: **dY al lui fc** = C-ul lui `proj-dX+gelu`, **X al lui proj** = `act`-ul lui `fc+gelu`. Acum producătorul face și
maximele parțiale, iar `q8_wmax` sare acele matrici. **Aceiași biți** (maximul nu depinde de ordine; SIMULARE). Același număr de
lansări.

## Ce e nou în crate-uri (doar adăugări)
- Programe: `nvidia_ga104::mm_s8_v9::V9N_NT_RS_GELU_PM` (SHA-256
  `86473cbeed1b0d8b2d3e556e03699e3c2f7e2320cd0e85c925369d5fbf0660f8`, 128 registre, aceeași memorie comună ca `_gelu`),
  `V9N_NT_RS_GELUF_PM` (`002f6d0667d15223eae73b072c5260ec26fb440d9bc6e14df3f6c439626215d8`, 128 registre),
  `nvidia_ga104::q8_step::WSCALE_G` (`b51d10ffb158c91fd3ddd4a02e8d9c58784e3108c324da1af179ca22437e20af`, 24 registre).
- `q8_train::Plan::pmax_area(&dyx, base, (w, w_bytes), (g, g_bytes), &avoid) -> PmaxArea` — găsește producătorii și așază zona:
  tabelele (128 B pe pereche) la `base`, apoi zonele parțialelor. `base`: aliniat la 256, **după** zona perechilor (`dyx`), fără
  suprapunere cu `avoid` (puneți acolo toate zonele de azi: cea pe 8 biți, `wq`, `dyx`, `cst`, …). La #513 lot 6: **24 de perechi,
  13 zone × 1 179 648 B = 15,34 MB** (+ 3 KiB tabele). **Scrieți `area.table_bytes` la `area.base` o dată**, înainte de primul pas
  (ca tabelele lui `-wqa`); zonele parțialelor nu trebuie puse pe 0.
- `q8_train::finish_pmax(zone, zone_va, &list, &qmds, n_in, out, &plan, q8_programs, wq_programs, &dyx, &area,
  PmaxPrograms { gelu_pm, geluf_pm, wscale_g })` — rescrie pe loc cei 24 de producători (program + `pm` în cbuf) și cele trei
  rotunjiri ale perechilor lor (tabelul nou; `q8_wscale` → `q8_wscale_g`). **Lista, ordinea și lungimea nu se schimbă**; felurile
  devin `Product { prog: "mm_s8_v9n_nt_rs_gelu_pm" / "…_geluf_pm" }` și `Round { prog: "q8_wscale_g" }` (profilul le numește singur).
- Model pentru teste: `gpu_sim::cmdproc::{mm_s8_v9n_nt_rs_gelu_pm_on_cpu, mm_s8_v9n_nt_rs_geluf_pm_on_cpu, q8_wscale_g_on_cpu}`
  (needs: `MM_S8_V9N_RS_NEEDS` pentru produse).

## Rândul (pasul): `--pas-q8-pmax`
Peste implicitele de azi ale lui `--pas-q8` (`-wqa -cst`): încărcați cele 3 programe la adrese proprii (aliniate la 256, fără
suprapunere — atenție, `q8_rows_w` are 76 KB), faceți zona cu `pmax_area` și chemați `finish_pmax` **după `finish_cst` /
`finish_pp`**, înainte de `finish_wsu` (merge înainte sau după `finish_rows_w`). **Nu cu `-csw` sau `-wsf`** (refuză: perechile nu
mai au `q8_wmax` / `q8_wscale` de azi). Martorul = același rând fără `-pmax`, în aceeași pornire; ordinea propusă: martor / `-pmax`
/ martor / `-pmax`.

## Ce aștept (predicțiile din §77; procente = cât de sigur)
- **P4**: `q8_wmax` pe perechi 3 621 → **1 700–1 900 µs**; `mm_s8_v9n_nt_rs_gelu` + `_geluf` (acum `_pm`) **+50…+250 µs**
  împreună (azi 7 419) (50 %).
- **P5**: pasul **−1,3 … −1,7 ms** față de martor (bandă −0,9 … −1,9) (45 %).
- **P6**: aceleași 10 pierderi și norme ca martorul (90 %).
- Regula (scrisă înainte): câștig ≥ 0,8 ms cu P6 → **implicit** sub `--pas-q8-wqa`; 0,3–0,8 → opțiune; sub 0,3 → nu intră. Dacă
  producătorii cresc cu > 400 µs, se trece la planul „capătul separat” (§77).

## Ce e nou pentru placă
**3 programe noi** (două variante ale înmulțirii cu un capăt mai lung, +15 % instrucțiuni, aceleași 128 registre și aceeași bucla K;
plus `q8_wscale_g`) și **15,34 MB de VRAM** în plus. Nicio scriere nouă în registrele plăcii, niciun firmware. Nimic din acestea n-a
rulat pe placă.

Teste: T401a–e (`crates/nvidia-ga104/tests/sim_c169_s77_pmax.rs`, programele în SIMULARE), T403a (modelul mic, 5 pași, trei
rânduri: pierderi, gradient, greutăți, copii int8 bit cu bit), T403b (#513 lot 2 și 6, CALCUL: 24 de producători, 13 zone, restul
zonei neatins, refuzurile) — `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`.
