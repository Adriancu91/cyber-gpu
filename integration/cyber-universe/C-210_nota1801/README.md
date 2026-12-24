# C-210, nota centrului 24 dec 18:01 — pentru sesiunea OS (doar propunere; Cyber-GPU nu scrie în `cyber-universe`)

Explicațiile întregi: `docs/C-210_NOTA1801_CERERE.md` din `cyber-gpu`. Locurile de mai jos sunt CITITE pe OS `main` @ `be9219b`
(P6-607). **Nimic de aici nu e compilat sau rulat în OS** (NETESTAT în QEMU).

`--nefinit-unde` (P6-607) e deja exact ce trebuie pentru proba (a): niciun punct, niciun model, niciun pas trimis înainte. CITIT și bun.
Pentru proba (b) lipsește un singur cuvânt:

## `--scara-513 <S>` — ultimul cuvânt, imediat după `--nefinit-unde` (altfel refuz cu motivul)
- Doar după `--nefinit-unde`, ca să moștenească „nimic scris, nimic trimis înainte”: semnătura punctului (`ckpt_513_signature`) nu conține
  S, deci o rulare la altă S nu are voie să scrie un punct pe care o rulare la 16.384 l-ar relua. (La o noapte P5 adevărată, după „da”-ul
  lui Kronos, S intră în semnătură — altă sarcină.)
- Locurile, ca la `--nefinit-unde` în `be9219b` (`ciclu.rs`: `board_command_form`, sufixul textului I9, `board_refusal_hint`, constanta,
  `board_test`, atomica pusă / ștearsă; `gpu_tur.rs`: un `AtomicU32` cu S, 0 = ca azi).
- `gpu_i14.rs`, `let scale = ts::LOSS_SCALE_513;` devine: `0` → `ts::LOSS_SCALE_513`, altfel `nvidia_ga104::nefinit::probe_scale(s as f32)?`
  (putere a lui 2 între 1.024 și 16.384). Aceeași variabilă `scale` merge azi la toate listele (`step_mixed*`, `micro_mixed*`), la toate
  cuvintele 1/(S·n) (`mixed_uploads`) și la împărțirea normei: nimic altceva de schimbat la calcul.
- Înaintea primei trimiteri: `nvidia_ga104::nefinit::check_scale_pair(&acc, &plan_cu_optimizatorul, &lista_ultimului_micro_lot, &uploads, scale)?`
  (pragul tăierii = MAX_NORM·S·n în fiecare lansare a normei ȘI 1/(S·n) la `res + 16`, din aceeași S; altfel refuz, nimic trimis) și
  `ScalePair::line()` în raport. `check_clip` rămâne cum e.
- Raportul: `scara S = 8192 (--scara-513, C-210 18:01; azi 16384): taierea la 1.000 pe media celor 4 micro-loturi (… lansari ale normei) si 1/(S*n) = … la res + 16 (biti 0x…), aceeasi S: DA`.

## Testele propuse (QEMU, `self_test`, fără placă)
- Rândul de la (a) + ` --scara-513 8192` trece `board_command`; fără `--nefinit-unde` înainte = refuz cu motivul.
- `--scara-513 12000` / `512` / `32768` = refuz (`probe_scale`); fără cuvânt: textul I9 la octet ca azi.
