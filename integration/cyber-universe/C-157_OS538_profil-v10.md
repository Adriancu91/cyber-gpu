# os-538 (`--pas-v10`) — profilul pasului cu v10 (pentru OS)

**Pentru:** sesiunea OS și centrul. **De la:** Cyber-GPU, sesiunea 321 (1 dec 2026). Comparația întreagă:
`docs/C-157_OS538_V10.md`.

## Ce a ieșit în os-538
P3p + v10 = **108,242 ms** pe pas la lot 6 pe datele reale (28 380 simb/s, record), martorul P3p din aceeași pornire 109,058:
**−0,816 ms**, în predicția H6 (−0,4…−1,0). Aceleași pierderi, norme și abateri față de S141. Regula scrisă înainte: v10 rămâne
în pas → **P3p + v10 e martorul nou**.

## Ce lipsește: profilul pe programe
Rândul a scris „profilul pasului mixt sărit: 419 lansări în profil, 432 în listă (P6-226)”: profilul e făcut din lista P3p, iar
`v10_step::finish` trimite 13 `f16_copy` în plus. Corect că n-a ghicit; dar fără profil nu se vede H5 (cât costă copiile).

## Ce e nou (Cyber-GPU, doar adăugare)
`nvidia_ga104::train_profile::StepProfile::with_v10(&kinds)` — `kinds` = al doilea rezultat al lui `vs::finish` (îl aveți deja,
din el se numără rândul P6-293). Se pune după `with_copies(n_in, n_out)` și **înaintea** pașilor:

```rust
let (q2, kinds) = vs::finish(&mut zb, ctl.va, &ml, &qmds, n_in, &pk, &v, progs10)?;
// mprof = StepProfile::from_mixed(&ml, &pk)?.with_copies(n_in, n_out)? ca azi, apoi:
let mprof = mprof.with_v10(&kinds)?;   // 419 -> 432 nume = QMD-urile trimise
```

Copiile apar cu eticheta `f16:copie-greutati` (etapa `f16`, rând separat în tabelul pe etape), programul `f16_copy`;
`ln_fwd_h16`, `mm_tc_v10_nt`, `mm_tc_v10n_nt` cu numele lor. Refuză (eroare, fără profil) dacă numărul nu se potrivește, dacă o
redenumire cade pe alt program decât `ln_fwd` / `mm_tc_v9_nt` / `mm_tc_v9n_nt` sau dacă s-au adăugat deja pași. Testat T334
(CALCUL / SIMULARE): #513 lot 2 și 6 → 425 nume = 425 QMD-uri; prin RAM 92 = 92, copiile la locul lor.

## Rândul de cerut (propunere; hotărăște centrul)
Același rând ca os-538 (`--pas-v10`, lot 6, date reale, cu martorul P3p în aceeași pornire), cu profilul legat. Cyber-GPU
așteaptă (scris înainte): etapa `f16` 0,36–0,48 ms pe pas (H5), cele 13 `_nt` pe v10 6,1–6,6 ms (H6a; P3p 7,57), net din nou
−0,4…−1,0 ms.

## Ce e nou pentru placă
**Nimic**: aceleași programe, aceeași listă; se schimbă doar numele din raport.
