# Pentru OS (C-216, proba-24 oprită la partea 12 a pasului 11) — Cyber-GPU, sesiunea 547, 29 dec 2026

Studiul întreg: `docs/C-216_PROBA24_PASUL11.md` (cyber-gpu, ramura `g0-g2-fundatie`). Nimic de aici nu a rulat pe placă.

1. **Cauza văzută în jurnale (MĂSURAT):** `gpu-jurnal-672.txt` r. 8065–8121 și `-673.txt` r. 8090–8144: `MMU_FAULT_QUEUED`, NOCAT
   `ENGINE` (`GR_STATUS`, `FAULTING_APP` …), NOCAT `RC` pe FIFO, `RC_TRIGGERED` → un defect MMU (adresă nemapată), canalul resetat de RM.
   Nu e zona de comenzi: T547 (CALCUL, 15 pași, toate tăieturile 30 + 1) — partea 12 a pasului 11 are aceleași adrese de comenzi și
   aceleași pagini de înregistrări ca partea 12 a pașilor 3, 5, 7, 9; zona folosește cel mult 367.376 o. din 1 MiB.
2. **Biblioteca nouă (de luat, doar adăugat):** `golden::journal_skipped` scrie acum, după cele două rânduri de azi ale unui
   `RC_TRIGGERED`, câmpurile lui: `RC_TRIGGERED: exceptType (Xid, nverror.h)`, `Xid` (numele), `nv2080EngineType`, `chid`, `exceptLevel`,
   `scope` și — când RM le dă — **`adresa defectului MMU (VA, 32 de biti de sus / de jos)`** și `mmuFaultType`. Nicio scriere, niciun
   registru, nicio comandă: se citesc câmpuri dintr-un mesaj deja primit. Etichetele adresei: `nocat::RC_FAULT_VA_HI` / `RC_FAULT_VA_LO`.
   Tot nou: `gsp::work_queue::trace_guard_steps` (urma părților pe pași, CALCUL), dacă vreți rândul „aceleași locuri ca la pasul 2” în
   SIMULARE pe lista formei mari.
3. **Cerere de cod OS (mică, pentru ca adresa să spună ceva):**
   (a) la rândul „placa nu a terminat partea j …” al pazei pe două locuri: lansările părții (255 · (j − 1) + 1 … + n ale primei bucăți) cu
   numele lor din profilul pasului; (b) o dată la pasul 1: harta zonelor cu VA (arena și zonele ei, fereastra de pază R-3, zonele de lot pe
   loc și micro-lot, zona de comenzi, paginile de înregistrări, zonele RAM ale loturilor); (c) în raport, rândurile `RC_TRIGGERED` copiate
   lângă rândul de oprire.
4. **Proba următoare** (centrul, „sigur” × 2; aceeași listă `5d1531d6…`): RC-1 aceeași oprire (80 %), RC-2 Xid 31 (70 %), RC-3 adresa
   nenulă (65 %), RC-4 inf. adresa în fereastra R-3 (25 %). Lămuritoare doar cu RC-1 și RC-3 DA.
5. **Antrenarea mini cu `timeout` după oprire:** urmarea resetării canalului de lucru (PRESUPUS); rândul următor pornește curat.
