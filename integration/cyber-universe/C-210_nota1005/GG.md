# Pentru sesiunea OS: încă cinci locuri la legarea `--garda-scara` (GG-1…GG-5) + RP-7

Cyber-GPU, sesiunea 509 (25 dec 2026). Completează `README.md` din acest dosar (GR-1…GR-8). **Propunere, NETESTATĂ în QEMU** — nu scriem în repo-ul OS.
Sursa: revizia de motor, hub `echipa-25/e25-revizie-motor/gata/economie-motor/GARDA-GR-CITIRE.md` §3 (rândurile OS `738dd068` sunt ale ei) și
`PROBA-MZO-R3.md` §4 RP-7. Biblioteca: `nvidia_ga104::nefinit` (doar adăugat, oprit implicit); predicțiile și rezultatele: `docs/C-210_GARDA_GG.md`
(T521 4 / 4 PASS, PROCESOR). Fără `--garda-scara` nimic nu se schimbă.

## Ce leagă OS-ul, în plus față de README
1. **GG-5, pornirea pazei:** `let mut guard = nefinit::guard_start(scara_513)?;` în locul lui `ScaleGuard::proposed(16384.0)?` (punctul 4 al README-ului,
   și la reluare ca `base` al lui `resumed`). Cu `--scara-513 8192 --garda-scara`, paza pornește de la 8 192 și nu crește peste el; fără `--scara-513`, ca azi (16 384).
2. **GG-1, S-ul listelor și al tăierii:** cu `--garda-scara`, în `prepare(k)` S-ul e `guard.s` în **toate** trei locurile: listele
   (`step_mixed_flash_accum` / `step_mixed_accum(…, s, acc_n)`, r. 18900 / 18902), `check_clip(&ml, s)` (r. 18915) și cuvântul. Înaintea trimiterii pasului:
   `guard.require_step_scales(&word, s_listelor, s_taierii)?` — refuz (`?`), nu un rând în raport. Plus `check_scale_pair_read_back` pe lista **pasului**
   la **fiecare** schimbare a lui S (nu doar cu `--scara-513` și nu doar la primul pas: fără `scale_seen`).
3. **GG-2, adresa cuvântului:** cuvântul se rescrie și se citește înapoi la `plan0.res + 16` (planul optimizatorului), cu
   `word.confirm_at(&acc, &plan0, adresa_citita, octetii, guard.s)?` în locul lui `confirm`. Cuvintele zonelor micro-loturilor (r. 18489-18500) rămân cu S-ul vechi
   și nu se citesc (comentariul de la r. 18489-18490); în QEMU, T-G3 să citească și un cuvânt de zonă, ca să se vadă că rămâne vechi și nefolosit.
4. **GG-3, cum se citește înapoi:** prin copia plăcii (`copy(...)`, ca `locate`, r. 20347), nu prin fereastra procesorului (`put_bytes` / `writer_mut`,
   r. 18453-18455) — fereastra arată doar că octeții au ajuns în fereastră. O copie de 4 octeți, doar la o schimbare a lui S.
5. **GG-4, reluarea fără pază:** la reluare (r. 22743-22748), fără `--garda-scara`:
   `nefinit::scale_key_without_guard(meta("scara"), s_rularii)?` — un punct scris de o rulare cu pază după o înjumătățire e refuzat cu mesaj (ca K5),
   nu reluat în tăcere la 16 384. Punctele vechi (fără cheie) trec ca azi.

## RP-7 (cod OS, doar observație)
`start_513_ok` (r. 22322-22330) cere cu `--start-pachet` `first <= ln V × 1,02`; pe loturile sintetice MT19937 modelul antrenat dă 11,437 > 9,898, deci
verdictul #513 iese „NU TRECE” pe rulări fără greșeală (M / Z / O / Z-R3, V4). Propunerea reviziei: pe loturi sintetice cu `--start-pachet`, pasul 1 judecat
față de referința startului (biții `0x4136fdfa`, tipăriți la r. 531) sau doar „finit”, iar verdictul „nejudecat la pornire” în loc de „NU”.
Până atunci, verdictele noastre se iau din RP-1, `200 / 200 … DA` și NaN (cum am făcut la 507).

## Ce ar dovedi în QEMU (propunere, în plus față de README)
- T-G5: `--scara-513 8192 --garda-scara` → rândul pazei arată `S acum 8192, plafon 8192`; fără `--scara-513` → `plafon 16384`.
- T-G6: un punct cu `scara=8192` reluat fără `--garda-scara` → refuz cu mesaj, pasul 1 netrimis.
- T-G3 (completat): după o refacere plantată, o listă lăsată intenționat la S-ul vechi → `require_step_scales` refuză înaintea trimiterii.
