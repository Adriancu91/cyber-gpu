# C-173 punctul 3a — golul dintre lansări: ce știm deja de pe placă și proba invalidărilor

Sesiunea 362, 4 dec 2026, în cloud, fără placă. Răspuns la propunerea OS `idei/2026-12-03-cyber-universe-c173-inregistrator.md`
(„un program gol de la Cyber-GPU, cu predicția scrisă înainte”). Planul și predicțiile de mai jos sunt scrise **înainte de cod**.

## 1. Proba golului există deja și rulează la fiecare pornire

- `launch_cost` (C-69, `i10-cost-lansare`) face exact ce cere OS-ul: un marcaj de start, 16 lansări ale programului `add64`
  (1 bloc × 64 fire, deja pe placă de la os-275), după fiecare o eliberare de semafor **cu marcă de timp și WFI** → placa își
  scrie singură ora; rândurile `kl` din jurnal.
- Din hub (`rezultate/os-automat/`, 268 de seturi `kl`, nov–dec; socoteala T387a, `tools/golul/kl_din_jurnale.py`):
  **mediana lansării 1 440 ns** (266 din 268 de seturi ≤ 1 500 ns; cel mai rapid 1 376 ns; 2 seturi cu ceasul plăcii încă
  jos, ~5,9 µs), stabil de la o pornire la alta (CALCUL pe jurnale).
- Deci golul „lansare + așteptarea ei + înregistrarea” e **~1,4 µs** cu un program minuscul — **sub pragul de 2 µs** din
  propunerea OS. După regula scrisă de OS: **înregistratorul (3a) nu merită**. În plus, un înregistrator ar scrie o dată
  QMD-urile și comenzile, adică partea procesorului, care e deja ascunsă (trimiterea în avans, 2 trimiteri pe pas).

## 2. Dar în pas lansările mici costă de ~3 ori mai mult

Profilul pasului pe 8 biți (os-576, ciclul 08:45, lot 6), cele mai mici lansări:

| Program | µs | lansări | µs pe lansare |
|---|---|---|---|
| `copy_b128` (lotul) | 33 | 7 | **4,7** |
| `mm_train` | 5 | 1 | **5** |
| `emb_back` | 105 | 2 | 52 |
| la generare: `kp embed lansare` (os-576) | — | 1 | **5,2** |

Față de `kl` (1,44 µs) rămân **~3 µs pe lansare** nelămurite. Diferența de trimitere dintre cele două:

| | `launch_cost` (`kl`) | pasul (`transfer::encode_sequence_fresh`) |
|---|---|---|
| invalidarea cache-urilor | **niciuna** | `INVALIDATE_SHADER_CACHES_NO_WFI` (instrucțiuni + date globale + constante) **înaintea fiecărei lansări** (reparația I14, C-139) |
| acțiunea lansării | `INVALIDATE_COPY_SCHEDULE` | `PREFETCH_SCHEDULE` (`work_queue::launch`) |
| programul | `add64`, 1 bloc | programe reale, 1–~20 000 blocuri, cod de 1–35 KiB |

Ipoteza (DEDUS, nemăsurată): o parte mare din cei ~3 µs = invalidarea de la fiecare lansare — mai ales cea a **instrucțiunilor**
(fiecare program își reîncarcă codul din L2 / memorie după fiecare invalidare). Reparația I14 avea nevoie doar de **datele
globale** (citirile `ld.global…constant` ale unui program vedeau valori vechi din L1, `docs/os-305_ANALIZA_I14.md`); codul
programelor nu se schimbă în timpul unei trimiteri, iar argumentele (cbuf-urile) sunt scrise de procesor înaintea ei, acoperite de
invalidarea de la început.

La ~422 de lansări pe pas (după `-wqa -cst -csw -lns`), 1 µs pe lansare = **0,42 ms pe pas**.

## 3. Proba: `--proba-gol-lansari` (același `add64`, nimic nou pentru placă)

O singură trimitere, patru serii de N = 64 de lansări `add64` (același QMD), fiecare lansare urmată de o înregistrare cu marcă de
timp și WFI, toate prin `work_queue::launch` (acțiunea pasului):

| Seria | înaintea fiecărei lansări |
|---|---|
| **G1** | nimic (o singură invalidare completă la începutul trimiterii) |
| **G2** | invalidarea completă (instrucțiuni + date globale + constante) = exact pasul de azi |
| **G3** | doar datele globale (ce a reparat I14) |
| **G4** | nimic (martorul lui G1, la sfârșit: arată deriva) |

Ce e nou pentru placă: **nimic** — programul `add64`, metoda `INVALIDATE_SHADER_CACHES_NO_WFI` (cu biții deja trimiși de pas;
G3 folosește doar unul dintre ei) și înregistrarea cu marcă de timp sunt toate deja pe placă.

## 4. Predicțiile (scrise înainte de cod)

| | Predicție | Siguranță |
|---|---|---|
| P1 | G1 mediana 1,35–1,55 µs (ca `kl`; acțiunea `PREFETCH_SCHEDULE` nu schimbă nimic măsurabil) | 80 % |
| P2 | G2 − G1 ≥ 0,5 µs (invalidarea completă costă vizibil); banda 0,5–3,2 µs, mijloc ~1,5 | 65 % |
| P3 | G3 − G1 ≤ 40 % din G2 − G1 (scumpă e invalidarea instrucțiunilor, nu a datelor) | 55 % |
| P4 | G4 în ±0,1 µs de G1 | 85 % |
| P5 | toate cele 4 × 64 de înregistrări prezente și în ordine; `add64` dă 3,0 pe toate cele 64 de valori | 95 % |

Limita probei (scrisă înainte): `add64` are cod mic (o linie de cache sau câteva); un program mare plătește reîncărcarea codului
mai scump. Proba dă deci o margine de jos pentru partea instrucțiunilor.

## 5. Regula de hotărâre (scrisă înainte)

- **G2 − G3 ≥ 0,5 µs** → piesa următoare: în pas, invalidarea dinaintea fiecărei lansări doar pentru datele globale
  (funcție nouă, prin adăugare: `encode_sequence_fresh_data`; `encode_sequence_fresh` rămâne neschimbată), cu rândul de pe placă
  „aceleași numere” (pierderi și norme bit cu bit față de martor) + martor alternat. Câștig prezis înainte de rând:
  (G2 − G3) × 422.
- **G2 − G1 < 0,5 µs** → invalidarea nu e cauza; cei ~3 µs vin din WFI + împărțirea blocurilor + programul; nimic de câștigat
  din felul trimiterii → 3a închis.
- Între cele două → doar notat, fără rând nou.
- Oricum: **3a (înregistratorul) nu se face** — `kl` 1,44 µs < 2 µs (regula OS-ului), iar înregistratorul nu scoate nici
  invalidările, nici WFI-ul.

## 6. Surse

- Ale noastre: `launch_cost.rs` (C-69), `transfer.rs` (`encode_sequence_fresh`, C-139), `gsp/work_queue.rs`
  (`invalidate_caches`, `launch`), `docs/os-305_ANALIZA_I14.md`.
- Câmpurile metodei `INVALIDATE_SHADER_CACHES_NO_WFI` (`INSTRUCTION` bit 0, `GLOBAL_DATA` bit 4, `CONSTANT` bit 12): antetul
  NVIDIA `clc7c0.h` (MIT), prin crate-ul generat `nvidia-rm570`.
- Cifrele de pe placă: `rezultate/os-automat/*/gpu-jurnal-*.txt` (`kl`), `ciclu-auto-20261204-0845.txt` (profilul pasului).

## 7. Rezultatul sesiunii (SIMULARE)

- Codul, doar adăugat în `launch_cost.rs`: `Before`, `GAP_SERIES`, `encode_gap_probe` (cuvântul pasului pentru G2 = cel al lui
  `work_queue::invalidate_caches`, lansarea = `work_queue::launch`), `analyze_gap_probe` → `GapProbe` (`lines`, `extra_ns`),
  `gap_probe_words`. `encode` / `analyze` (C-69) neschimbate.
- T387b (SIMULARE, ceasul modelului ales de test: 1 000 ns pe lansare + 10 ns pe metodă): medianele G1…G4 = 1 070 / 1 080 /
  1 080 / 1 070 ns, exact metoda în plus; 1 + 2 × 64 invalidări văzute de model; `add64` corect. Dovedește doar că
  codarea, înregistrările și citirea lor se potrivesc — **nimic despre placă**.
- T387c: între seriile G1…G4 diferă doar cuvântul invalidării (G2 = cuvântul pasului bit cu bit, G3 = doar bitul datelor globale).
- T387d: argumentele greșite nu codează nimic; o lansare refuzată = nicio cifră pentru toată proba.
- Nota pentru OS: `integration/cyber-universe/C-173_3a_proba-gol.md`. P1–P5 rămân de judecat pe placă.
