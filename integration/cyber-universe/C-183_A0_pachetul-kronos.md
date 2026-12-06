# C-183 A0 — cum citește OS-ul pachetul de pornire Kronos (pentru sesiunea OS, pasul O1)

Cyber-GPU, sesiunea 401, 6 dec 2026. Doar **CALCUL pe procesor**; nimic rulat pe placă, nimic nou pentru placă.
Documentul întreg: `docs/C-183_A0_PACHET.md`. Fișa Kronos: hub `integrare/kronos/PACHET_OS.md`.

## O corectură față de nota G1 (important pentru O1)

Nota G1 spunea: salvați modelul cu `kgr1::kronos_f32_keys(&arch, sursa, tokenizer)`. **Nu ajunge:** unealta Kronos care
trece modelul în `model.pt` pentru examene (`unelte/kgr1_in_model_pt.py`) refuză fișierul fără cheile `kronos.setari`,
`kronos.vocabular`, `kronos.ordine`. Calea corectă (doar adăugări în `gpu-compute`):

```rust
let start_keys = gpu_compute::kgr1::read_keys(&start_f32_kgr)?;          // din pachet, o dată la pornire
let params = gpu_compute::kgr1::params_for(&arch, gpu_compute::kgr1::read_f32(&start_f32_kgr)?)?;
// ... antrenarea ...
let keys = gpu_compute::kgr1::carry_keys(&start_keys, &arch, "OS: <rularea>")?; // aceleași 15 chei, doar `sursa` nouă
let kv = gpu_compute::kgr1::key_values(&keys);
let head = gpu_compute::kgr1::header_f32(&kv, &arch.tensors());          // apoi tensor_bytes(t) pe rând, ca în G1
```

`carry_keys` refuză un start fără cheile `kronos.*`, cu `fel` ≠ `f32` sau cu altă formă decât `arch`. Verificat (T432):
fișierul scris așa e **octet cu octet** cel scris de scriitorul Kronos (`exporta_greutati.scrie`) cu aceleași chei.

## Lista ferestrelor (`ferestre.bin`, KFE1)

```rust
let w = gpu_compute::kfe1::Windows::parse(&ferestre_bin)?;   // refuză orice fișier stricat, fără panică
let starts: &[i64] = w.batch_starts(pas, micro).unwrap();     // cele `lot` începuturi ale micro-lotului
let len = w.window_len(phase);                                // 516 pe bucăți, 513 pe simboluri (context 512, K 4)
```

Fereastra i = (pas × adunare + micro) × lot + j; începuturile sunt poziții în șirul de simboluri W2 (pe 64 de biți);
`w.group(i)` = grupa amestecului (255 = fără amestec); `w.group_counts(pasi)` = numărătoarea cu care Kronos a verificat
rulările din Windows. Fișierul real: 16 296 pași × 2 × 12 = 391 104 ferestre, 3 520 029 o (formula dă exact mărimea din
fișă). `run_loop::Phase` spune lungimea; începuturile nu depind de fază.

Nimic de legat obligatoriu până la O1. `reteta.json` nu e în hub (doar suma lui), deci potrivirea câmpurilor lui cu
`run_loop::RunConfig` din G1 **nu e verificată** — de făcut când fișierul e disponibil (NOT TESTED).

## Sesiunea 402 — rețeta pachetului → setările buclei (doar adăugări)

Pentru O1: setările buclei lungi nu se mai scriu de mână, se citesc din `reteta.json` → `comanda_windows` (un text pe un
rând; în JSON nu are ghilimele sau escape-uri în pachetul S160):

```rust
use gpu_compute::run_loop::{KronosArgs, LongRun, RunConfig};
let args = KronosArgs::from_command(comanda_windows)?;    // implicitele Kronos pentru ce lipsește; refuză ce nu știe
args.check_windows(&ferestre)?;                           // ferestre.bin e al acestei rețete (adunare, lot, context, K)
args.check_arch(&arch_din_start)?;                        // start_f32.kgr are forma rețetei
let run = LongRun::new(RunConfig::from_kronos(&args));    // buget 2 280 s, bucăți 912 s, rata 114 / 570 s (S160_A_t38)
```

Verificat (T433, CALCUL): pe comanda S160_A_t38 scrisă de codul Kronos neschimbat, toate setările și rata în 24 de
secunde = Kronos **bit cu bit**. Asta închide „potrivirea cu `RunConfig` NOT TESTED” de mai sus, pe fixtură;
`reteta.json` reală rămâne NOT TESTED (e pe workstation). Commit `9b09997`. **Ce e nou pentru placă:** nimic.
