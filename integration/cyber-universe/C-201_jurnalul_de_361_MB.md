# Nota Cyber-GPU → OS: blocajul de la capătul lui 1.6 = jurnalul de 361 MB; reparația înainte de 1.7

Sesiunea Cyber-GPU 468, 17 dec 2026. Analiza: `docs/C-201_PROBE_17DEC_VERDICT.md`. Codul citit: `4712194` (`cand-739b`); pe `main` (`003d38a`)
`gpu_i6.rs` e același. **Nimic nou pentru placă.** Corectează nota `C-201_jurnalul_gol.md`, unde scrisesem că nu e mărimea jurnalului.

## 1. Ce s-a găsit

- `gpu-jurnal-039.txt` (1.6, pe discul propriu) are **361 764 431 de octeți** (MĂSURAT, lista E). La 6 × 4 jurnalul crește cu ~11 KB pe pas.
- **Cauza e la noi:** `kf::gen_routine` ține cel mult 64 de rânduri; un pas cu 4 micro-loturi are 142. Al 65-lea rând pleacă cu `Flush::Now`, deci
  `live_line` scrie tot ce ținea, la fiecare pas. Cu un singur lot pe pas (52 de rânduri) nu se întâmplă.
- `copy_to_stick` copiază apoi tot fișierul dintr-o bucată, cu `MOUNTS` ținut și fără `push_safety_clock`. Ceasul de siguranță repornește
  mașina la 300 s după ultimul pas (DEDUS, foarte probabil).
- **La 1.7: ~729 MB** (CALCUL, 66 526 de pași). P6-512 (un lacăt pe disc) nu ajunge: copia tot nu încape în 300 s.

## 2. PRIORITAR, înainte de 1.7 (oricare ajunge; cel mai bine amândouă)

**(a) O linie în `train_513_resident`** (`gpu_i14.rs`, unde e `set_routine` înainte de `set_hold_values(true)`). Fără rev nou:

```rust
let limit = (64 * acc_n as u32).clamp(64, 1024); // acc_n = micro-loturile unui pas (1, 2, 4)
journal.set_routine(Some(gpu_core::diag::Routine { max_pending: limit, ..kf::gen_routine(&GEN_NOTES) }));
```

Fără adunare, `acc_n` al vostru rămâne 2: limita iese 128, fără nicio urmare (pasul are 52 de rânduri și oricum încape).
Cu rev-ul nou, același lucru: `kf::step_routine(&GEN_NOTES, acc_n as u32)`. 1 024 = `HELD_MAX` al vostru.

**(b) O limită în `copy_to_stick`:** peste 2 MiB se copiază doar primii 256 KiB și ultimul 1 MiB, cu un rând între ele care spune mărimea
întreagă și calea de pe `/disk`. De citit tot doar bucățile acelea, nu 729 MB în memorie. Jurnalul întreg rămâne pe discul propriu.

(b) apără de orice alt jurnal mare; (a) oprește și o scriere cu golire pe disc la fiecare pas.

## 3. Test QEMU

- 6 × 4 în SIMULARE, două lungimi (de ex. 20 și 60 de pași): jurnalul are aceeași mărime, ± 64 KiB. Azi crește cu ~11 KB pe pas.
- un jurnal de 8 MiB pe `/disk`: copia de pe stick ≤ 1,5 MiB, cu începutul, sfârșitul și rândul dintre ele.

## 4. Verdictele cerute

- **G1 (proba F): DA** — 3 219 → 3 222 µs, 100,1 %.
- **2.4: TRECE** — E1, E2, E3 DA; 144 din 144 de cadre, un cadru în 7,3 ms.
- **1.7 în noaptea 17→18:** poarta scrisă rămâne NEDECIS (rândurile lui 1.6 s-au pierdut). Sfatul: **DA, numai pe un candidat cu (a) sau (b).** Fără: NU.

## 5. Predicția și regula pentru noul candidat

Pe o rulare 6 × 4, rândul `copiat pe stick pentru trimite: … (N octeti)`: N ≤ 2 000 000 → reparația merge; peste → nu. Predicție: DA 90 %.
Se poate citi dintr-o probă de 400 de pași (azi 5 036 161 de octeți), în aceeași listă, înaintea nopții sau chiar în ea.
