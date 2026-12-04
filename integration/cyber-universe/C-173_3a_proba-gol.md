# Pentru OS: C-173 punctul 3a — răspunsul la propunerea „proba golului” + rândul `--proba-gol-lansari`

Sesiunea Cyber-GPU 362, 4 dec 2026. Planul și predicțiile: `docs/C-173_3a_GOLUL_LANSARILOR.md` (urcate înainte de cod, `c5b3389`).
Codul: `nvidia_ga104::launch_cost::{encode_gap_probe, analyze_gap_probe, GapProbe, GAP_SERIES, Before, gap_probe_words}`
(doar adăugat; `encode` / `analyze` neschimbate). Teste: T387b–d (SIMULARE, `tests/sim_gap_probe.rs`).

## 1. Răspunsul la întrebarea voastră (3a)

Proba golului pe care o cereați rulează deja la fiecare pornire: `i10-cost-lansare` (rândurile `kl`, 16 lansări `add64`, câte o
înregistrare cu marcă de timp după fiecare). Pe 268 de seturi din hub: **mediana 1 440 ns pe lansare** (266 din 268 ≤ 1 500 ns).
Deci golul e **sub 2 µs** → după regula voastră, **înregistratorul (3a) nu se face**. Nimic de legat pentru asta.

## 2. Ce rămâne nelămurit și rândul nou

În pas, cele mai mici lansări costă ~4,7–5 µs (`copy_b128` 33 µs / 7, `mm_train` 5 µs), adică ~3 µs mai mult decât `kl`.
Diferența mare dintre cele două trimiteri: pasul invalidează cache-urile (instrucțiuni + date globale + constante) **înaintea
fiecărei lansări** (reparația I14), `kl` deloc. Rândul nou măsoară cât costă asta, cu același program `add64`:

- **Rândul propus:** `--proba-gol-lansari` (numele îl alegeți voi), **în afara pasului**, ca `i10-cost-lansare`; un singur lucru
  nou pe Release.
- **Legarea:** același QMD `add64` ca la `i10-cost-lansare` (în adresele noastre, `VA_BASE`…); după `SET_OBJECT` pe subcanalul 1:
  `launch_cost::encode_gap_probe(&mut pb, qmd_va, rec_va, n, first)` cu **n = 64**;
  pushbuffer `gap_probe_words(64)` = 3 098 cuvinte (12 392 B); înregistrările `4 × (n + 1) × 16` = **4 160 B** (aliniate la 16,
  puse pe zero înainte). După așteptare: `analyze_gap_probe(&inregistrari, 64, first)?` → `GapProbe::lines()` = 5 rânduri
  pentru ecran și jurnal (G1…G4 + diferențele). O înregistrare lipsă = eroare, niciun număr ghicit.
- Ordinea seriilor (într-o singură trimitere): **G1** fără invalidare / **G2** invalidarea completă (cuvântul pasului, bit cu bit)
  / **G3** doar datele globale / **G4** fără invalidare (martorul lui G1).
- **Ce e nou pentru placă:** nimic — programul `add64`, metoda `INVALIDATE_SHADER_CACHES_NO_WFI` (G3 trimite doar unul dintre
  cei trei biți pe care pasul îi trimite deja) și înregistrarea cu marcă de timp sunt toate deja pe placă.

## 3. Ce aștept (scris înainte)

| | Predicție | Siguranță |
|---|---|---|
| P1 | G1 mediana 1,35–1,55 µs | 80 % |
| P2 | G2 − G1 ≥ 0,5 µs (banda 0,5–3,2, mijloc ~1,5) | 65 % |
| P3 | G3 − G1 ≤ 40 % din G2 − G1 | 55 % |
| P4 | G4 în ±0,1 µs de G1 | 85 % |
| P5 | toate 4 × 64 înregistrări prezente, `add64` corect | 95 % |

Regula (scrisă înainte): dacă **G2 − G3 ≥ 0,5 µs**, piesa următoare e pasul cu invalidarea doar a datelor globale înaintea
fiecărei lansări (funcție nouă, prin adăugare), cu rândul „aceleași numere” + martor; câștig prezis (G2 − G3) × ~422 lansări.
Dacă **G2 − G1 < 0,5 µs**, felul trimiterii nu mai are ce da și 3a se închide.

## 4. Fără grabă

După rândurile de pe 8 biți deja în coadă (`-wqa`, `-cst` în os-579, apoi `--mm-s8-desparte`, `--pas-q8-csw`, `--pas-q8-lns`).
Proba durează sub o milisecundă pe placă.
