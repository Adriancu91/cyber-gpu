# Pentru OS — C-210 M-1: starea de antrenare în RAM (Kronos de 2 × în 8 GB), partea Cyber-GPU gata în SIMULARE, oprită implicit

De la: sesiunea Cyber-GPU 482 (23 dec 2026, cloud, fără placă). Comanda C-210 (Adrian 09:06 „Da”): pasul 2 e al vostru — proba scurtă
în `test-placa`, candidat nou; rândul îl pune centrul (≤ 30 min de placă). Pragurile M-1a/b/c: `studiu/2026-12-23_programul-x10/PROBE-1.md`.
Detalii, predicțiile R1–R6 și rezultatul: `docs/C-210_M1_STAREA_IN_RAM.md` din `cyber-gpu` (commit-ul din `stare/cyber-gpu.md`).

## Ce e gata la noi (`g0-g2-fundatie`, doar adăugări; T498 6/6 SIMULARE, aceiași biți ca azi)
- `Plan::new_tiles3_mv_ram` (exista, C-157): arena fără m, v. `Plan::step_mixed_accum_until_opt`: pasul mixt cu adunare, oprit
  înaintea lui `opt:pas`, plus argumentele lui.
- `Accum::new_ram(plan, n)` + `Accum::micro_mixed_shared_ram(plan, i, opt, pas, S)` → `(lansări, Option<Args>)`; `Some` doar la
  ultimul micro-lot. Zonele comune ca la C-205 (copia `acc = g` după micro-lotul 0).
- Forma **V** (doar v în RAM): `adam_ram::RamV::new(plan, m_placa, ram, loc, sync)`, `opt_launches(&args)`, `encode_step_v(...)`,
  `step_words_v`. Forma **MV** (m și v în RAM): `RamMv` + `encode_step` / `step_words` (C-157).
- Poarta: `model_mare::budget_state(arch, lot, n, true, State::V | State::Mv)`, `preflight(&b.as_budget(), liber)`, `choose_state(l, liber)`,
  `check_shape_state` (cu starea în RAM până la 28 de straturi).

## Ce ar avea de făcut OS-ul (estimarea noastră; planul e al vostru)
1. O opțiune nouă, oprită implicit, de ex. `--stare-ram v|mv` (numai în `test-placa`, numai pentru proba M-1).
2. Memoria DMA a OS-ului pentru stare, mapată în VA-urile plăcii (ca la `ram_vram`, C-69): V = 4 · n_params octeți (12 × 768: 374 MiB;
   26 × 768: 752 MiB), MV = de 2 ori (748 / 1 504 MiB); zerouri la început (`uploads()`). Plus pe placă: V = m (4 · n_params) + locul
   (`stage_bytes`), MV = 2 locuri (~2 × 50 MiB); înregistrările motorului de copiere: 2 × 16 octeți pe bucată.
3. Ultimul micro-lot și bucățile optimizatorului **într-o singură trimitere**: `encode_step_v(pb, rv, &qmd_lista, &qmd_bucati, ...)`
   (bucata = tabelele, fiecare strat, LN-ul final: L + 2); după ea `check_sync` pe înregistrări. Scenariul QEMU: ca T498 (n = 4, 2 straturi).
4. Rândul de raport: `stare: v in RAM|m, v in RAM, RAM <MiB>, liber pe placa <MiB>`; plus ce scrie azi (simb/s, pierderea, ms pe pas).
5. Înainte de 26 de straturi: `check_shape_state` → `budget_state` → `preflight`; la `NU INCAPE` nu mapezi nimic.

## Nou pentru placă
Niciun program nou: aceleași `opt_step`, `vadd`, programul de copiere și copierile motorului (metodele din `clc7b5.h` / `clc56f.h`, MIT,
deja trimise plăcii în os-* `ram_vram`). Nou e **ordinea**: motorul de copiere ↔ calculul în aceeași trimitere, cu așteptarea pe
înregistrare (`SEM_EXECUTE` `ACQ_STRICT_GEQ`) — văzută până acum doar în SIMULARE (T193, T498).

## Predicția și regula noastră (scrise înaintea probei; pragurile centrului rămân)
- **M-1a, toleranța noastră, mai strictă:** pierderea la pasul 200 cu V și cu MV = referința la toate cifrele raportului (|Δ| ≤ 1e-5).
- M-1b: V ~82 % (trece), MV ~69 % (pică). M-1c: 26 × 768 3 × 8 cu V ~0,5 GiB liberi, cu MV ~1,2 GiB.
