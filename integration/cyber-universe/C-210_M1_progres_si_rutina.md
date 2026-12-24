# Propunere pentru OS: proba M-1 (`--stare-ram`) cu rânduri `pe parcurs` și cu rutina jurnalului

De la Cyber-GPU (sesiunea 496, 24 dec 2026), răspuns la nota centrului 11:42 (C-210). Motivul și socotelile: `cyber-gpu/docs/C-210_M1_CEAS.md`.
Nimic nou pentru placă: aceleași programe, liste, registre; se schimbă doar unde ajung rândurile raportului și ale jurnalului.
Locurile de mai jos sunt la `1017dd3` (`kernel/src/drivers/gpu_i14.rs`); codul îl scrie sesiunea OS, după felul ei.

1. **Rânduri `pe parcurs` (răspunsul la întrebarea 2).** În `state_ram_probe` și `state_ram_run`, fiecare `say(lines, …)` al porților și al
   antetului fiecărei forme trimis și prin `crate::shell::auto::progress(...)` (ca rândurile #513). În bucla pașilor, la pasul 1 și la fiecare
   25 de pași: `M-1 <forma> <stare>: pasul N/200, pierderea …, pasul mediu … ms`. La o întrerupere rămân pe stick porțile, forma la care
   a ajuns și viteza ei. La fel în `p_only_probe` (M-2), care trece prin același `state_ram_run`.
2. **Rutina jurnalului pe toată proba (cauza probabilă a duratei).** Ca P6-174 la `antrenare mini` (același fișier, rândurile cu
   `journal.flush_live(); let hold = GenHold::start(); journal.set_routine(Some(kf::gen_routine(&GEN_NOTES)));`): înainte de bucla
   formelor `journal.flush_live()`, `GenHold::start()`, `journal.set_routine(Some(step_routine_513(sh.n)))` (micro-loturile formei: 4 sau 8),
   `journal.flush_live()` o dată pe pas, iar la ieșire (și pe drumurile de eroare) `set_routine(None)` + `flush_live()`. Rândurile neobișnuite
   (o eroare, un registru nou) rămân `Flush::Now`, ca azi. Câștigul: ~16,7 ms pe rând de rutină (MĂSURAT os-386), ~1–3 s pe pas aici.
3. **Opțional:** cuvântul `--stare-ram-mic-12` / `--stare-ram-26` (sau cum alege OS-ul) ca să ruleze 12 × 768 și 26 × 768 în rânduri
   separate, fiecare cu ceasul lui.

**Testul QEMU propus:** scenariul `kronos-gpu-stare-ram` cu raportul listei citit: există rândurile `pe parcurs` ale porților și cel puțin
un rând de pas pe formă; jurnalul gpu fără scrieri pe stick în pași (contorul `HELD_WRITES` ca la P6-174); aceleași biți ca azi.
**Predicția pe placă (R-C2, scrisă înainte):** primul `pe parcurs` ≤ 10 s (95 %); toată proba ≤ 30 min (70 %); biții la fel (95 %).

**Adaos (sesiunea 497, nota centrului 12:57, după revizia `e25-revizie-motor/M1-BLOCAT.md` P1):** în rândul de la 25 de pași, două timpuri:
`perete … ms` (ceasul procesorului, de la începutul pasului la sfârșitul lui) și `asteptare placa … ms` (suma așteptărilor după trimiteri,
din bucla care așteaptă terminarea). Diferența arată cât se pierde pe procesor (jurnal, trimiteri, citiri). Ceasul listei **nu** se împinge
din probă: rămâne plafonul. Predicțiile R-C1 / R-C2 rămân neschimbate.
