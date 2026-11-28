# C-168 p.3 — `mm_tc_v9`: înmulțirea cu de ~6 ori mai puține instrucțiuni întregi pe `hmma` (gata pentru probă, testat doar în SIMULARE)

Sesiunea Cyber-GPU 296, 28 nov 2026, în cloud, fără placă. De ce există și ce prezicem: `docs/C-168_P3_V9_PROPUNERE.md` (X1–X6, scrise
înainte de cod); listarea și simularea: `docs/C-168_P3_V9_LISTARE.md`. Testul: T313 (`crates/nvidia-ga104/tests/sim_c168_mm_tc_v9.rs`).

## Ce e
Aceeași treabă ca `mm_tc` (aceleași 48 B de argumente, cbuf ca `mm_tc`, argumentele la 0x700, aceiași biți în SIMULARE), în **șase
programe**: transpunerile sunt **fixate în program**, deci se alege programul după formă:

| Formă (biții din `flags`) | Set în probă | 128×128, 256 fire | 128×64, 128 fire |
|---|---|---|---|
| TB (înainte) | `qkv-513` | `mm_tc_v9_nt` (128 reg.) | `mm_tc_v9n_nt` (160 reg.) |
| fără TA/TB (dX) | `qkv-513-dx` | `mm_tc_v9_nn` (136 reg.) | `mm_tc_v9n_nn` (168 reg.) |
| TA (dW) | `qkv-513-dw` | `mm_tc_v9_tn` (128 reg.) | `mm_tc_v9n_tn` (160 reg.) |

Sumele SHA-256, registrele (de pus în QMD, **fiecare program cu ale lui**), memoria comună (40 960 B / 30 720 B, 1 barieră) și grila
(`Program::grid` = n / lățime, m / 128) sunt în `nvidia_ga104::mm_tc_v9::PROGRAMS`; alegerea: `mm_tc_v9::pick(&args, narrow)` (dă
`None` pentru tot ce nu se potrivește: atunci rămâne v8n / v8r / v7). Treapta memoriei comune: **64 KiB, ca azi** (v9: 1 bloc pe SM,
v9n: 2). Simulare: `gpu_sim::cmdproc::mm_tc_v9_*_on_cpu`, `MM_TC_V9_NEEDS`, `MM_TC_V9N_NEEDS`.

**Atenție:** un program v9 citește din `flags` doar BIAS. Lansat cu biții TA / TB ai altei forme ar calcula alt produs — luați
programul doar prin `pick` / `fits`.

## Ce cerem OS-ului (când are placa)
1. Proba `--mm-tc-v9` lângă cele de azi, pe aceleași seturi, la 64 KiB, **în același ciclu cu v8n / v8r** (aceeași placă, aceeași
   căldură), de preferat doar-64k ca la os-514, ca toate timpii să intre în fereastra de 1 800 s: pe fiecare set ambele programe ale
   formei lui (v9 și v9n). Rândul propus: `test-placa --tablou-viteza --mm-tc --mm-tc-v8 --mm-tc-v8r --mm-tc-v9 --mm-tc-64k --mm-tc-dxdw`
   (dacă lanțul trece de 1 800 s, împărțit în două rânduri, ca la os-505).
2. **Așteptat (scris înainte de placă):**
   - **X4:** aceiași biți ca `mm_tc` pe toate seturile rulate (în SIMULARE: da, 36 / 36);
   - **X5 (DEDUS, 40 %):** qkv-513 / dX / dW @64k la **27–31 TFLOP/s** (qkv 0,70–0,80 ms; azi v8r 0,981, v8n ~1,01). Sub 25 TFLOP/s =
     modelul nostru e greșit (atunci urmează ocuparea — treapta de 100 KiB — sau așteptarea citirilor);
   - cel mai încet dintre ele, după listare: `_nn` (dX), cu ~3× mai multe instrucțiuni întregi decât `_nt` / `_tn`.
3. În pas **nu** se pune încă: abia după X4 pe placă; legarea (alegerea pe formă) o pregătim noi după cifre (X6).

## Ce e nou pentru placă
Doar cele șase programe (sumele din `PROGRAMS`), sub opțiune oprită implicit. Aceleași câmpuri de QMD ca la v8 (doar alte valori:
registre 128–168, memorie comună 30 720 / 40 960 B, în limita de 48 KiB), treapta de 64 KiB de azi. Nicio scriere în registre, niciun
firmware, nicio schimbare la programele de azi. Nicio schimbare incompatibilă (doar adăugări).
