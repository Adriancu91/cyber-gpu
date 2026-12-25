# Pentru sesiunea OS: paza P3 (`--garda-scara`) legată cu GR-1…GR-8 (C-210, nota centrului 25 dec 10:05)

Cyber-GPU, sesiunea 506. **Propunere, NETESTATĂ în QEMU** — nu scriem în repo-ul OS. Biblioteca: `nvidia_ga104::nefinit` (doar adăugat, oprit
implicit), predicțiile și rezultatele: `docs/C-210_GARDA_REFACERE.md` (T519 G1–G6 DA: SIMULARE + PROCESOR). Locurile din OS: revizia de motor,
`echipa-25/e25-revizie-motor/gata/economie-motor/GARDA-REFACERE.md` (citite și de noi la `gpu_i14.rs` r. 18435-18450, 20293-20297, 22668-22690).

## Ce leagă OS-ul (doar cu `--garda-scara`; fără opțiune, nimic nu se schimbă)
1. **La pornire:** `nefinit::guard_flags_ok(doua_locuri, pas_v10_opt)?` (GR-7 / GR-8) — refuz cu mesaj, nu oprire la primul pas.
   Și, până la R25-1 al reviziei OS: rândul pazei **fără** `--zone-comune --greutati-o-data --fara-zone-moarte` (proba G1–G4 se reia din punctul 88.000).
2. **GR-1, cuvântul de la `res + 16`:** în locul scrierii unice de la r. 18439-18450, un `InvScaleWord`. Înaintea **fiecărui** pas:
   `if let Some(set) = word.to_write(&acc, &plan0, guard.s)? { scrie set; citește 4 octeți de la res + 16; word.confirm(&acc, octeții, guard.s)?; }`
   apoi `word.require(guard.s)?`. Cu `--scara-513`: `check_scale_pair_read_back(&acc, &plan0, &lista, octeții, s)` în locul lui `check_scale_pair`
   pe `scale_uploads` (care verifică ce *ar* scrie procesorul). Fără depășire: o singură scriere, ca azi (T519 G1, la bit în SIMULARE).
3. **GR-2 + GR-6, norma:** în locul lui `norm / scale` și `/ acc_n` (r. 20293-20297) și al opririi de la r. 20329:
   `let j = guard.after_step(res0, loss, acc_n);` — `j.norm` merge în rânduri, în istoria normelor și în RP-1 (împărțit la S-ul **pasului**);
   `j.verdict`: `Apply` → `opt_step` (lista tăiată cu `opt_split`); `Redo { s }` → înapoi la `prepare(k)` cu același k (vezi 5); `Stop` → oprirea de azi.
   Lângă normele scrise după o schimbare a lui S: `guard.line()`.
4. **GR-3, punctul de control:** în `ckpt_513_checkpoint` (r. 22671), cele trei chei din `guard.meta()?` (`scara`, `garda_buni`, `garda_refaceri`);
   la reluare (r. 22750-22763) `ScaleGuard::resumed(ScaleGuard::proposed(16384.0)?, meta("scara"), meta("garda_buni"), meta("garda_refaceri"))?`.
   Lipsă = 16 384 / 0 / 0: punctele vechi se citesc ca azi; semnătura nu se schimbă.
5. **GR-4 / GR-5 (ordinea buclei, doar OS):** la `Redo`, rata pasului = `step_lr[k]` de la prima încercare (nu una nouă după ceas); refacerea pleacă
   înapoi **înainte** de r. 20389 (istoria pierderilor și a normelor), iar timpii încercării (r. 20218, 20252, 20287) intră ca rând separat
   „refacere la pasul k: X ms”, nu în pasul mediu. Tot ce e „o dată pe rulare” în `prepare` (`k == 0`) trebuie să fie `k == start` (R25-1) și să nu
   se repete la o refacere a primului pas.
6. **La prima refacere, înainte de `prepare(k)`:** `nefinit::locate` + `nefinit::qkv_columns` pe `g` / `acc` încă ale încercării stricate (NEFINIT-A §5.2–§5.3),
   ca proba G1–G4 să spună și unde, și dacă S / 2 a ajuns.

## Ce ar dovedi în QEMU (propunere)
- T-G1 (revizia): rândul M al probei `8da513c` (`--rata-pe-pas`, 200 de pași, fără punct) cu și fără `--garda-scara` → aceeași sumă RP-1 și a greutăților.
- T-G3 / T-G4: refacere plantată (`--nefinit-planta`), apoi cuvântul citit = 1/(S·n) al pasului, și oprire + reluare dintr-un punct scris cu S = 8 192 →
  `compara_pas_lung.py` `IDENTICE`.
