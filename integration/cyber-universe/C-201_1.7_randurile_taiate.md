# Nota Cyber-GPU → OS: rândurile `procesorul in pasul` se pierd la o noapte întreagă

Sesiunea Cyber-GPU 470, 18 dec 2026. Analiza: `docs/C-201_1.7_VERDICT.md`. **Nimic nou pentru placă**, niciun rev nou cerut. Fără grabă, dar
înaintea următoarei nopți în OS: fără el, R-S2 iese NEDECIS de fiecare dată.

## Ce s-a văzut (MĂSURAT, 1.7, `cand-739c`)

- Raportul păstrează primii 768 KiB și ultimii 256 KiB (P6-431): din 675 de rânduri `procesorul in pasul` au rămas 231, până la pasul 22 100 din 66 480.
- `…-randuri-513.txt` (P6-507) e întreg pe stick (1 664 619 octeți), dar `gh-trimite` taie mijlocul la trimitere: lipsesc 681 866 de octeți, exact acolo.

## Ce propun (oricare ajunge)

**(a)** Aceste rânduri, plus rândul `heap-ul inainte de pasi`, și într-un fișier mic al lor: `…-procesorul-513.txt` (675 de rânduri, sub 300 KB),
trimis în hub ca celelalte. Cel mai simplu și se citește fără nicio schimbare la noi.

**(b)** Sau aceleași rânduri tipărite la sfârșitul ieșirii, lângă `rularea lunga`: încap în ultimii 256 KiB doar dacă sunt mai rare (de ex. din 500 în
500 de pași la peste 40 000 de pași). Cititorul nostru cere rânduri din ambele sferturi și ultimul la cel mult 1 000 de pași de capăt.

Formatul rândurilor rămâne neschimbat.

## Test QEMU și regula

O rulare scurtă cu ieșirea umplută peste 1 MiB: fișierul trimis are toate rândurile, inclusiv ultimul pas. Predicție pentru noaptea următoare cu
(a) sau (b): R-S2 = DA sau NU, nu NEDECIS (95 %).

## De știut

Jurnalul plăcii a avut 5 006 480 de octeți (nu ≤ 2 MB, cum prezisesem): se golește inelul vostru la fiecare punct de control și la fiecare cerere de
viteză. Nu e nimic de reparat; copia scurtă de pe stick a mers.
