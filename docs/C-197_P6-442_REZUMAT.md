# C-197: rândul de rezumat 0x20 din proba P6-442 (înainte de treapta 4)

Sesiunea Cyber-GPU 451 (cloud, fără placă), 12 dec 2026 09:15. Regula și predicțiile C-197 rămân cele scrise ÎNAINTE, în
`docs/C-197_0X20.md` §4 și `docs/C-197_3A_BIS_VERDICT.md` §4; aici doar se citește un rând nou. Citirea: T463
(`crates/nvidia-ga104/tests/calc_c197_p6_442.rs`), cu `c197_verdict::parse_report` + `judge`.

## 1. Ce e nou în hub (MĂSURAT pe placă)

Proba P6-442 (`cand-668b`, `4b3a434`), 12 dec 07:08–07:46: `test-placa --baza --date-reale --viteza-513 --lot-513 6
--pasi-513 20000 --punct-513 5000`, cheile `permite-paznic-nucleu` + `permite-0x20-notat` (regula C-197 pornită). Centrul:
TRECE, 20 000 / 20 000. Raportul: `rezultate/os-automat/2026-12-12/ciclu-auto-20261212-0746.txt` (rândul 3235) și jurnalul
`gpu-jurnal-530.txt` (rândurile 12924–12932). Rândul, neschimbat:

`kw ceas termic rezumat: 40003 citiri, temperatura 34..66 grade C, puterea maxima 280483 mW, citiri cu tabloul neschimbat
37160; 0x20 notat (C-197): 1 intinderi, 144 ms in total, cea mai lunga 144 ms, ceasul minim 992 la mie din maximul fara 0x20`

Este **primul rând de rezumat C-197 ajuns în hub** (cel al lui 3A bis lipsește în continuare).

## 2. Citirea (aceeași regulă, nu e verdict pe 3A bis)

| | Răspuns | De ce |
|---|---|---|
| 0x20 a apărut? (P1) | **DA, o dată, 144 ms** | o întindere; ~2 pași din ~20 000 |
| Ceasul în 0x20 ≥ 900 ‰ (P3) | **DA, 992 ‰** | ceasul nucleului aproape neatins |
| Vreo gardă / oprire C-197 | **NU** | nicio „oprirea ceasului”; proba a trecut |
| Pasul în întindere (P2, regula 5 %) | **NEDECIS** | raportul nu are rândul pe întindere, nici timpii pașilor din jur |

Pe ce se vede, **regula C-197 nu e declanșată** și poate rămâne pentru treapta 4 (cum spune verdictul 3A bis). Predicțiile
pentru noaptea de azi (scrise la 03:40) nu se schimbă: o întindere de 144 ms e sub pragul de 60 s al predicției, dar asta nu
e cifra nopții.

## 3. Ce am găsit în OS (citit în cod, `cyber-universe` `ce28984`)

Rândul pe întindere `kw 0x20 notat (C-197) la … ms (…): lucrul continua` lipsește din raport, deși rezumatul numără 1
întindere. Cauza, în codul OS: la rulările lungi, rândurile ceasului termic de pe pașii care nu se afișează merg într-un
tampon aruncat (`gpu_i14.rs`, `step_dashboard(…, if show { lines } else { quiet })`, P6-409 / P6-427). Rândul pe întindere
se scrie tot acolo, deci se pierde aproape mereu. Fără el, P2 și partea de 5 % a regulii nu se pot judeca la noapte.

Propunerea pentru OS (nu sarcină, nu pentru noaptea de azi — „un singur lucru nou pe probă”):
`integration/cyber-universe/C-197_rand_intindere.md`.
