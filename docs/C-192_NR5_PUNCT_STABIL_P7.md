# C-192 nr. 5 — punctul stabil nou [SG-13 b] și ce s-a ales de lanțul pe placă P7

Sesiunea 447, 8 dec 2026, ~18:05–19:00 (ora României), în cloud, **fără placă**. Nicio linie de cod schimbată; nimic nou
pentru placă. Etichete: MĂSURAT (cifră de pe placa reală), CALCUL (socoteală pe gazdă pe cifre existente), DEDUS (concluzia
noastră), CITIT (scris așa în sursă).

## 0. Pe scurt (pentru Adrian și centru)

- **Tag-ul vechi nu există pe GitHub.** `stabil-2026-10-23` n-a putut fi urcat niciodată din cloud: depozitul `cyber-gpu` nu are
  **niciun** tag (verificat azi cu `git ls-remote` și API-ul GitHub). Punctul de revenire de azi e doar commit-ul `41e44ba`,
  care există pe ramura `g0-g2-fundatie`.
- **Propunerea pentru punctul stabil nou: `89632df`** — exact versiunea driverului din `os-630`, pe care s-a măsurat pe placă
  cifra martor (70,334 ms pe pas, de două ori identic). CI verde pe ambele compilatoare (stable + nightly). Față de `41e44ba`,
  interfața publică s-a schimbat **doar prin adăugare** (o singură excepție, știută din octombrie: `GSP_VERSION`, §2).
- **P7 (lanțul pe placă):** aprobat de Adrian pe 21 nov (16:27), în 3 trepte, „la rândul lui”. **N-a ajuns niciodată la rând:**
  niciun cod, nicio treaptă predată, nimic pe placă. Lucrul s-a mutat pe motorul de antrenare (C-160 / C-161). Socotit pe cifrele
  deja măsurate, la antrenare ar aduce **cel mult ~1–3,5 %** din pas (CALCUL, §3). Recomandarea: rămâne nefăcut; nu se reia fără
  o decizie nouă a lui Adrian.

## 1. Punctul stabil nou — ce propun și cum se pune

| Întrebare | Răspuns | Eticheta |
|---|---|---|
| Ce commit | `89632df0fce7e30b54abe1bdb0b2289fc8acf428` (8 dec 01:26, „C-173 F: F7 cu adunarea loturilor”) | CITIT |
| De ce acesta | `os-630` îl fixează în `kernel/Cargo.toml` și `Cargo.lock` (repo OS, tag `os-630`); pe `os-630` s-a măsurat martorul 70,334 ms (8 dec 07:40 și 08:13) și F7 63,907 ms | MĂSURAT (prin OS) |
| E pe ramura noastră | da, strămoș al lui `g0-g2-fundatie` (`git merge-base --is-ancestor`) | CITIT |
| CI | `crates (stable)` + `crates (nightly)`: success (rularea 47944466591) | CITIT |
| Interfața publică față de `41e44ba` | doar adăugări; o excepție știută (§2) | CALCUL (text) |
| Ce NU e în el | citirea pachetului F7 (`f7_long`, `ab1478c`) — încă nerulată pe placă | — |

**Alternativa:** după ce rândurile pachetului F7 (CEREREA OS `fcd0e80`) ies pe placă, `ab1478c` (dependența OS din `main`) devine
la fel de bun și mai nou. Verificarea §2 e făcută și pe el: același rezultat. Alegerea e a centrului.

**Cum se pune (doar centrul, cu Adrian; din cloud nu se poate):** pe un calculator cu dreptul de scriere pe `cyber-gpu`:

```
git clone https://github.com/Adriancu91/cyber-gpu && cd cyber-gpu
git tag -a stabil-2026-12-08 89632df0fce7e30b54abe1bdb0b2289fc8acf428 -m "Punct stabil: driverul din os-630 (martor 70,334 ms pe placa)"
git push origin stabil-2026-12-08
```

Opțional, în aceeași trecere (centrul hotărăște): și tag-ul vechi, ca să existe cu adevărat:
`git tag -a stabil-2026-10-23 41e44ba -m "Punct stabil 23 oct 2026" && git push origin stabil-2026-10-23`.
Sau din pagina GitHub: Releases → „Draft a new release” → „Choose a tag” → numele de mai sus → „Target”: commit-ul.

## 2. Verificarea interfeței publice (`gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`)

Metoda (oricine o poate repeta): `git diff -U0 41e44ba <commit> -- crates/<crate>/src`, rândurile scoase care conțin `pub`,
comparate cu rândurile adăugate (un rând mutat nu e o ștergere). Plus: nicio sursă ștearsă sau redenumită (`git diff --name-status`).

| Crate | `41e44ba` → `89632df`: rânduri `pub` adăugate / scoase | Scoase fără pereche |
|---|---|---|
| `gpu-core` | +27 / −0 | 0 |
| `gpu-pci` | +57 / −0 | 0 |
| `gpu-compute` | +611 / −0 | 0 |
| `nvidia-ga104` | +4 616 / −1 | 1: `pub const GSP_VERSION: &str = "535.113.01"` → acum `"570.144"` (schimbarea firmware-ului, sesiunea 5, oct 2026; deja notată) |

Spre `ab1478c`: aceleași cifre, `nvidia-ga104` +4 728 / −1 (aceeași excepție). Rândurile ne-`pub` scoase din `nvidia-ga104` (97)
sunt funcții private (citirea ROM, pașii I0–I4 vechi), texte și teste. **Limita metodei:** e o verificare pe text; o semnătură
schimbată pe un rând de continuare ar scăpa. Dovada mai tare e consumatorul real: OS-ul `os-630` se construiește cu `89632df`
(CI-ul OS, Release publicat).

Am găsit și corectat o greșeală în propriul filtru la prima rulare (`^-[^-]` înghițea litera „p” din rândurile care încep cu
`pub` → arăta 0 ștergeri); cifrele de mai sus sunt din a doua rulare, cu filtrul reparat.

## 3. Ce s-a ales de lanțul pe placă P7

**Istoria (CITIT, hub `arhiva/2026-12-08/COMENZI.md`):**
- 20 nov, sesiunea 127: studiul (`docs/C-147_PUNCTUL6_LANT.md`, `f19f8be`) — regula „trei surse” îndeplinită pentru formă;
  câștig estimat mic după dieta driverului (−0,1…0,26 ms pe simbol, la generare); risc: placa scrie în QMD (`HW_ONLY_*`), iar noi
  refolosim QMD-urile. Ordinea: treapta 0 (doar citire) → 1 → 2 → 3 → 3b.
- 21 nov 16:27: **Adrian aprobă P7** în 3 trepte, „la rândul lui” (după poziția lentă, P8 și predările în așteptare), fiecare
  predată separat, cu proba „aceleași 16 simboluri” și întoarcere automată la `EachLaunch`. Treapta 3b și
  `SM_GLOBAL_CACHING_ENABLE` rămân în afara „da”-ului.
- Tot 21 nov: motorul de antrenare devine lucrul principal (C-160 / C-161). P7 n-a mai ajuns la rând.
- 23 nov (`docs/C-157_P7_SIMBOL_PE_PLACA.md`): generarea fără drum la procesor s-a făcut **fără** lanț (`embed_dev`).

**Azi (CITIT în cod):** niciun câmp `DEPENDENT_QMD*` folosit în codul nostru Rust (doar în antetele generate); `SeqMode` are tot
`Once` / `EachLaunch` / `PerLayer`. Nicio treaptă predată OS-ului, nimic pe placă.

**Cât ar aduce acum, la antrenare (CALCUL pe cifre MĂSURATE):**
- Pasul martor: 70,334 ms (os-630); ~494 de lansări pe pas (rândurile `-pmax`, 5 dec, aceleași pierderi).
- Golul unei lansări mici pe placă: mediana `kl` **1,44 µs** (sesiunea 362, 266 / 268 seturi ≤ 1,5 µs); lansările mici din pas
  ~4,7–5 µs (ipoteza: golirea completă a memoriei rapide dinaintea fiecărei lansări, nemăsurată — proba `--proba-gol-lansari`
  e parcată [SG-8, SG-12]).
- Plafonul: lanțul poate scoate cel mult costul dintre lansări: 494 × 1,44 µs = **0,71 ms (1,0 %)**; chiar dacă ar scoate tot
  timpul lansărilor mici, 494 × 5 µs = **2,47 ms (3,5 %)**. Plafon, nu predicție: câștigul real e sub el (DEDUS).

**Recomandarea (DEDUS; decizia e a lui Adrian):** P7 rămâne nefăcut și **nu se reia singur**. Câștigul maxim e mic față de F7
(−6,4 ms MĂSURAT) și de antrenarea lungă în OS (SG-8), iar riscul e real (felul de trimitere care a trecut I14 se schimbă). Dacă
se vrea vreodată, întâi proba ieftină a golului (`--proba-gol-lansari`, gata în cod), care arată cât din cei ~5 µs e golirea; abia
apoi treptele P7. „Da”-ul din 21 nov rămâne valabil pentru treptele 1–3, dar nu e în coada C-192.

## 4. Ce NU s-a făcut
- Niciun tag urcat (din cloud nu se poate; nu am încercat).
- Nicio linie de cod; nimic nou pentru placă; nicio scriere în alt repo.
