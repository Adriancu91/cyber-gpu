# C-197 — verdictul G1…G3, H1, H2 pe proba `cand-708c`; ce mai creștea în pregătirea pasului (reparat la noi); G1 pentru 1.7

Sesiunea 463 (15 dec 2026, 18:06–, cloud, fără placă). Regulile au fost scrise ÎNAINTEA probei: G1…G3 în
`C-197_CAND691C_VERDICT.md` §4, H1 / H2 în `C-197_CAND708A_VERDICT.md` §5. Pragurile sunt neschimbate.

## 1. Ce s-a rulat (MĂSURAT, pe placă)

- `cand-708c` = OS `c9ccd3a` (`cyber-gpu` `0fc1265` + P6-477 + P6-478), 15 dec, raport 15:14:
  `test-placa --baza --lot-513 6 --pasi-513 20000 --punct-513 5000`. 20 000 / 20 000, `TRECE`.
- Raportul: hub `rezultate/os-automat/2026-12-15/ciclu-auto-20261215-1514.txt` (sha256
  `b938f25a0b4e3d284814cc1f02900c427f9bba1a4882b970bef60f729c814393`); rândurile folosite, neschimbate, în
  `crates/nvidia-ga104/tests/date/c197_cand708c_os_1215_1514.txt`. Citirea: T474.
- **Abatere de la probă:** predicția cerea al doilea test al pornirii; acesta a fost singurul (130 de blocuri libere înainte de
  pași, nu 662). H1 și H2 sunt deci citite în condiții mai ușoare. Cu 0 noduri pe pas nu cred că schimbă răspunsul, dar nu e probat.

## 2. Verdictul

| Regula (scrisă înainte) | Cifra (MĂSURAT) | Verdict | Predicția mea |
|---|---|---|---|
| **G1** pregătirea, ultimul sfert ≤ 105 % din primul | 3 275 → 3 670 µs = **112,1 %** | **NU** | DA 85 % — **greșită** |
| **G2** pregătirea, primul sfert ≤ 7,8 ms | 3,28 ms | **DA** | — |
| **G3** R-S1 și R-S2 | heap 774 → 782 MiB; pasul 70 522 → 70 509 µs | **DA** | DA 90 % — împlinită |
| **H1** nodurile, primul sfert ≤ 200 000 pe pas | 0 | **DA** | DA 80 % — împlinită |
| **H2** pregătirea, primul sfert ≤ 5,5 ms | 3,28 ms | **DA** | DA 80 % — împlinită |

- **Lista liberă e rezolvată** (pregătirea 10,46 → 3,28 ms față de `cand-708a`). P4 al OS-ului (pasul) = R-S2: DA.
- **G1 rămâne NU** după regulă, deci sfatul meu pentru **noaptea 1.7 e tot „NU ÎNCĂ”** (`gate_for_night`). Nu schimb pragul.
- **Cât contează în practică (CALCUL):** creșterea e de 0,4 ms în 20 000 de pași, iar placa o ascunde (rezervă de ~61 ms pe pas):
  ar ajunge să lungească pasul abia după ~2,3 milioane de pași. Centrul poate hotărî altfel, știind asta.

## 3. Cauza: o socoteală a noastră care creștea cu numărul pasului

Pe sferturi pregătirea e 3 275 / 3 410 / 3 555 / 3 670 µs: o linie dreaptă, **~26 ns în plus la fiecare pas**, cu 0 noduri parcurse
(MĂSURAT). Deci nu alocatorul. În cod, `AdamW::scalars(t)` (`gpu-compute`) făcea β1ᵗ și β2ᵗ prin `t` înmulțiri de la capăt, la
fiecare pas. Nucleul OS-ului e construit pentru `x86_64-unknown-none`, unde numerele cu virgulă se socotesc prin program:
aceeași buclă, construită pentru aceeași țintă și rulată pe procesorul din cloud, costă **~17–23 ns pe pas** (măsurat pe gazdă,
NU pe workstation). Aceeași formă și aceeași mărime ca pe placă: cauza e foarte probabilă; o confirmă doar G1 pe rev-ul nou.

Greșeala de judecată din sesiunea 462: am pus toată creșterea pe seama listei libere; partea asta era ascunsă sub ea.

## 4. Reparația

Puterile lui 0,999 pleacă dintr-un tabel făcut la construire (din 256 în 256 de pași, prin **aceleași** înmulțiri la rând), iar
bucla se oprește când puterea nu mai schimbă rezultatul. Cel mult 256 de înmulțiri pentru β2 și 360 pentru β1, la orice pas:
pe ținta OS-ului, pe gazdă, cel mult ~5 µs la orice pas (înainte ~400 µs la pasul 20 000).

Rezultatul e **identic la bit** cu bucla veche la toți pașii 1–60 000, pentru 7 valori ale lui β, plus pasul 400 000 (T475) →
la placă ajung aceleași numere. Interfața e neschimbată. Pe placă: NETESTAT.

## 5. G1 pentru 1.7: se poate citi chiar pe 1.6 (scris ÎNAINTEA oricărei rulări 1.6)

Ca să nu mai cer o probă separată: **dacă 1.6 rulează cu rev-ul nou, G1 se citește pe rândurile ei** — aceleași sferturi
(pașii 11…n/4 și ultimul sfert, fără rândurile cu punct de control), același prag de 105 %. O probă separată de 20 000 de pași cu
rev-ul nou e la fel de bună. Restul regulii din `C-201_P3_K1_REGULA.md` rămâne cum e: N1–N3, R-S1…R-S3, iar **D1–D3 pentru 1.7
tot pe sferturi și tot doar după R-S2 = NU** (nu era nimic de schimbat la ele).

În 1.6 pregătirea face lista de 4 ori pe pas (lot 6 × adunare 4), deci cu rev-ul vechi creșterea ar fi ~4 × 26 ns pe pas.

Predicții (rev-ul nou):

| | 20 000 de pași, ca azi | 1.6 |
|---|---|---|
| G1 ≤ 105 % | DA 88 % | DA 82 % |
| creșterea pregătirii ≤ 5 ns pe pas (`prep_ns_per_step`) | 80 % | — |
| pregătirea, primul sfert | ≤ 3,4 ms (85 %) | — |
| pasul întreg neschimbat (± 1 %) | 90 % | — |

Dacă 1.6 rulează totuși cu rev-ul vechi (`0fc1265`): G1 NU (75 %), restul regulii 1.6 neatins; noaptea rămâne „NU ÎNCĂ” de la mine.
CALCUL pentru 1.7 cu rev-ul vechi: ~7 ms în plus la pasul 67 300, dintr-un pas de ~271 ms, ascunși de placă.

## 6. Cod și teste

- `gpu_compute::train::AdamW::scalars` (intern), `c197_scurgere::{h1, h2, prep_ns_per_step, H1_MAX_NODES, H2_MAX_US}` (adăugate).
- T474 (`calc_c197_cand708c.rs`) 3 / 3, T475 (în `gpu-compute`) 1 / 1: CALCUL pe gazdă. Nimic de aici nu a rulat pe placă.
