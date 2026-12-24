# C-210, nota centrului 22:05 — verdictul probei „VITEZA nr. 4 + zonele comune” și ce cumpărăm cu cei 1 117 MiB

Sesiunea Cyber-GPU 502, 24 dec 2026, ~22:07– (ora României), în cloud, **FĂRĂ placă**. Proba: `cand-834b` (OS `be9219b`), 21:33–21:51,
rândurile M / Z / O ale cererii OS `1017dd3`, fără `--ferestre-pachet` (loturi sintetice); cifrele: `rezultate/2026-12-24-workstation-v4/REZULTAT.md`
din hub (rapoartele `ciclu-auto-20261224-2139` / `-2144` / `-2150`). Testul nou: **T516** (`crates/nvidia-ga104/tests/calc_c210_ce_cumparam.rs`,
CALCUL pe cifre MĂSURATE). Nimic de aici n-a rulat pe RTX 3070 Ti.

**Etichete:** MĂSURAT = cifră din rapoartele plăcii; CALCUL = socoteala bibliotecii (`model_mare`); DEDUS = estimare.

## 1. Verdictul pe regulile scrise înainte (nu se schimbă după cifre)

Regulile: `docs/C-210_V4_GREUTATI_O_DATA.md` §2 și `integration/cyber-universe/C-210_V4_greutati_o_data.md` („martor = același candidat
fără opțiune”; opțiunea merge doar cu zonele comune, deci martorul lui O este Z); zonele comune: `docs/C-205_ZONE_COMUNE.md` §1.

| Ce | Regula / predicția (scrise înainte) | Cifra (MĂSURAT) | Verdict |
|---|---|---|---|
| Zonele comune: memoria | la 12 straturi „eliberează ~1,1 GiB (marja +671 → +1 788 MiB)” | 1 144 176 KiB = **1 117 MiB** rămași liberi; copiile nu se mai fac | **DA** |
| Zonele comune: costul copiei `acc = g` | „~2 ms copia, nemăsurată” (DEDUS, fără regulă) | Z − M = **+2,215 ms** (+0,8 %) | în estimare (informativ) |
| V4-6 (lansări) | 12 QMD mai puțin pe pasul 6 × 4 | 1 965 → **1 953 (−12)** | **DA** |
| R-V4b (pasul) | mediana −4 … −6 ms față de martor (60 %) | O − Z = **−5,712 ms** | **DA** |
| R-V4a (pierderile) | toate cele 200 de pierderi la bit cu martorul (90 %) | pașii 1–2: aceleași la toate cifrele tipărite; de la pasul 3 rata e alta (`--rata-kronos` merge după ceas: 4,343889e-5 / 4,446672e-5 / 4,331383e-5 la pasul 2) | **NEDECIS** — regula nu se poate aplica pe aceste rânduri |

- **R-V4a NEDECIS, nu NU:** cu rata diferită de la pasul 3, greutățile se despart din pricina ratei, nu a opțiunii. Iar „la toate cifrele tipărite”
  (4 zecimale) nu e „la bit”. Pentru verdict trebuie rândurile M / Z / O cu o rată care nu depinde de ceas (cererea centrului (a) către OS), și
  pierderile tipărite cu toate cifrele (sau biții). Regula rămâne aceeași: toate 200 identice.
- Observație (nu verdict): Z are tot 1 965 de lansări ca M, deși are în plus copia `acc = g`. Ori OS-ul o numără în afara lansărilor (copia merge
  prin motorul de copiere), ori M are și el o lansare pe care Z n-o are. De confirmat de sesiunea OS; nu schimbă nimic din verdict.
- Față de M (drumul de azi), O e **−3,497 ms (−1,3 %)**: copia zonelor comune (+2,2 ms) mănâncă o parte din câștigul V4.
- Pentru Kronos: **zonele comune și V4 nu schimbă niciun număr** (aceleași programe, aceeași ordine a sumelor; Z1–Z3 și V4-1 la bit în SIMULARE).
  Pașii 1–2 de pe placă sunt la fel la toate cifrele. Deci A / B-ul lui Kronos nu e necesar pentru ele; dovada la bit pe placă vine din rândurile (a).

## 2. Ce cumpărăm cu cei 1 117 MiB — predicțiile T516 (scrise ÎNAINTEA testului; regula nu se schimbă după cifre)

Socoteala: `model_mare::gate` (aceleași praguri: rezerva 256 MiB, „ÎNCAPE” = cel puțin 512 MiB peste rezervă, „LA LIMITĂ” = 0 … 512). Starea AdamW
pe placă peste tot. **Liberul înaintea arenei** nu l-a scris niciun raport; îl scoatem din proba de azi: liberul MĂSURAT în timpul antrenării
(Z: 2 024 MiB, M: ≈ 907 MiB) + ce ține forma nopții după bibliotecă. R-3 (−390 MiB la lot 6, 0 ms, aceleași numere) e doar propus (`docs/C-210_ECONOMIA_MOTORULUI.md` §5);
la alt lot îl socotim proporțional cu lotul (DEDUS: toate cele trei piese țin de lot). P comun = M-2 (în bibliotecă, `p_only`).

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| C1 | liberul înaintea arenei, scos din Z și din M | cele două cifre la ≤ 20 MiB una de alta și între 7 222 și 7 624 MiB (7 372 / 7 474 MĂSURAT ± 150) | DA, 85 % |
| C2 | cele 3 copii ale zonelor după bibliotecă | M − Z în bibliotecă = 1 117 ± 5 MiB | DA, 95 % |
| C3 | costul copiei `acc = g` după `step_us` | Z − M în bibliotecă în 2,215 ± 0,5 ms | DA, 70 % |
| C4 | 16 × 768 la 6 × 4, zone comune | LA LIMITĂ, marja +150 … +400 MiB la liberul din C1 | DA, 75 % |
| C5 | 16 × 768 la 6 × 4, zone comune + R-3 | ÎNCAPE | DA, 70 % |
| C6 | 16 × 768 la 3 × 8, zone comune | ÎNCAPE | DA, 95 % |
| C7 | 26 × 768 la 3 × 8, zone comune | NU ÎNCAPE, lipsesc 100 … 400 MiB; la 6 × 4 lipsesc peste 1 000 | DA, 70 % |
| C8 | 26 × 768 la 3 × 8, zone comune + P comun | ÎNCAPE | DA, 70 % |
| C9 | 12 × 768 la 12 × 2 (zone comune) și 24 × 1, fără alte economii | NU ÎNCAPE la amândouă | DA, 85 % |
| C10 | pasul pe simbol la 12 × 2 față de 6 × 4 (DEDUS, `step_us`, legea lanțului 11,17 + 9,88 · lot ms) | cu 4 … 10 % mai rapid | DA, 70 % |

Rezultatul e la §3 (scris după rulare).
