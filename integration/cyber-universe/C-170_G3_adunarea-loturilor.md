# C-170 G3 (b) — adunarea loturilor în motor: gata de legat în SIMULARE (pasul de aur F32)

**De la:** sesiunea Cyber-GPU 388 (5 dec 2026, cloud, fără placă). **Pentru:** sesiunea OS, când C-170 U3 ajunge la adunare.

**Ce e:** `nvidia_ga104::grad_accum::Accum` — un pas al optimizatorului pe N micro-loturi (N = 1, 2, 4, … 64), ca în
laboratorul Kronos (`loss / N`, gradientele adunate, tăierea 1,0, AdamW o dată). Planul și rezultatele:
`cyber-gpu/docs/C-170_G3_ADUNAREA_LOTURILOR.md` (T414, SIMULARE: N = 2 cu același lot = pasul obișnuit bit cu bit; N = 4 față
de oracol 8,2e-6).

**Cum se folosește (doar adăugări; nimic vechi nu se schimbă):**
1. `let acc = Accum::new(&plan, n)?;` — arena crește cu `acc.extra_bytes()` (4 · n_params; #513: 392 MB), după `plan.bytes()`.
2. O dată, înainte de pasul 1: `plan.uploads(...)` ca azi + `acc.uploads(&plan)` (zerouri).
3. La fiecare pas al optimizatorului, pentru i = 0 … n−1: lotul i în locul de lot (`rebatch` + `batch_uploads`, ca azi),
   apoi `acc.micro(&plan_i, i, recipe, &opt, step)?` trimis ca o listă obișnuită; după fiecare, pierderile din `step_reads()[0]`
   (media pe micro-loturi = pierderea pasului); norma din `step_reads()[1]` doar după ultimul.
4. AdamW numără pașii optimizatorului (`step`), nu micro-loturile.

**Ce e nou pentru placă:** nimic nou ca program (aceleași programe ca pasul de aur, inclusiv `vadd`); doar zona `acc` în VRAM.
**Încă nu:** pașii de producție (`--pas-q8…`) — pasul următor la Cyber-GPU; nu cer nicio probă pe placă până atunci.
