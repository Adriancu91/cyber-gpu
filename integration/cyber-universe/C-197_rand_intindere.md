# Propunere pentru OS: rândul pe întindere C-197 să nu se piardă la rulările lungi

De la: Cyber-GPU, sesiunea 451 (12 dec 2026). Stare: **propunere** — devine sarcină doar dacă centrul o trece în
`COMENZI.md`. Nu pentru treapta 4 de azi (rulează pe codul dovedit). Nimic nou pentru placă: aceeași pagină a tabloului.

## Ce se vede
Proba P6-442 (`cand-668b`): rezumatul spune `0x20 notat (C-197): 1 intinderi, 144 ms …`, dar rândul
`kw 0x20 notat (C-197) la … ms (…)` nu e în raport.

## De ce (citit în `kernel/src/drivers/gpu_i14.rs`, `ce28984`)
`step_dashboard(p, …, journal, if show { &mut *lines } else { &mut quiet })` (după pas, ~rândul 18295) și la fel pentru
citirea „sub sarcina” (~rândul 18011): pe pașii neafișați, rândurile merg în `quiet`, care se aruncă. Rândul pe întindere
din `gpu_golden.rs::observe` (~rândul 871) e împins în același `lines`, deci se pierde.

## Ce propun (mic, prin adăugare)
1. După fiecare `step_dashboard` pe un pas neafișat: rândurile din `quiet` care conțin `kw 0x20 notat (C-197) la` se mută
   în `lines` (sunt puține: unul pe întindere; plafon propus 200 pe rulare, apoi doar numărul celor sărite).
2. Opțional, pentru P2: în același rând, timpul pasului curent și mediana ultimilor 60 de pași (ms), ca regula „> +5 % într-o
   întindere” să se poată citi mecanic (`cyber-gpu`: `c197_verdict::judge`, argumentul `worst_step_change_permille`).

## Cum se testează (QEMU, SIMULARE)
Testul existent din `gpu_tur.rs` (P6-438) cu o rulare lungă în care întinderea cade pe un pas neafișat: rândul trebuie să
apară în ieșire. La noi: T463 `stretch_lines_missing()` trebuie să devină `false` pe raportul următor.
