# C-169 IV — două studii scurte, fără placă: (a) mărimea paginilor operanzilor, (b) timpul pasului din afara programelor

Sesiunea Cyber-GPU 309, 30 nov 2026 (~00:00, ora României), în cloud, **fără placă**. Cererea: `COMENZI.md` C-169 punctul 6.
Etichete: **MĂSURAT** = de pe placa noastră; **DEDUS** = socoteală; **IPOTEZĂ** = nedovedit; **CALCUL** = citit din codul nostru.

## (a) Ce mărime de pagină mapează driverul nostru pentru operanzi?

**Răspunsul din cod (CALCUL): doar pagini de 4 KiB, pentru tot.** `nvidia_ga104::mmu`:
- `PAGE = 0x1000` și toate funcțiile de mapare (`map`, `map_pages`, alocatorul de adrese) lucrează în pași de 4 KiB;
- intrarea PD0 („dual”) e scrisă de `encode_dual_pde` cu **jumătatea mare (64 KiB) INVALIDĂ** și doar jumătatea mică spre un
  tabel de pagini de 4 KiB; nicăieri nu se scrie o intrare de 2 MiB (PDE cu `IS_PTE`).

Deci un operand qkv f32 de 18,9 MB (A, 6144×768) = **~4 600 de pagini**; o fâșie de 128 de rânduri citită de un bloc v9 (pas de
rând 3 072 B) atinge ~96 de pagini doar pentru A. Driverele obișnuite (CUDA) mapează memoria plăcii în pagini mari (2 MiB / 64 KiB)
— comportament public, cunoscut din documentația și uneltele lor, nu din codul lor.

**Ar scurta paginile mari citirile? (IPOTEZĂ, nedovedită):** dacă tabelul de traducere al adreselor de pe SM (TLB) are puține
intrări, cu pagini de 4 KiB acoperă de 16 ori (64 KiB) până la 512 ori (2 MiB) mai puțină memorie, iar citirile din L2 ar aștepta
traducerea. Mărimile TLB-ului pe GA104 **nu sunt publice**; ce avem MĂSURAT nu desparte TLB-ul de L2: v9 trage ~0,82 TB/s din L2
(os-517 / os-523), iar P3l a arătat că bucata cea mai mare de peste circuitele tensoriale e citirea operanzilor (64–78 %, os-523).
Asta e compatibil și cu „L2 plin”, și cu „traduceri lente”.

**Cum s-ar afla, curat (propunere, NU făcută):**
1. Fără nimic nou pentru placă: aceeași înmulțire v9n pe qkv cu operanzii așezați la adrese care încap în **mai puține pagini
   distincte pe bloc** nu se poate (așezarea rândurilor e dată de formă). Deci nu există o probă fără pagini mari.
2. Cu ceva nou pentru placă: maparea unei zone (operanzii) cu pagini de **64 KiB** prin jumătatea mare a intrării PD0 (câmpurile
   `NV_MMU_VER2_DUAL_PDE_*_BIG` din antetele NVIDIA MIT pe care le folosim deja) și aceeași înmulțire @100k pe ambele mapări,
   aceiași biți, timpii alături. E **o scriere nouă în tabelele de pagini** (nu în registre), deci: cod în spatele unei opțiuni
   oprite implicit, SIMULARE întâi, pe placă doar cu acordul lui Adrian.
- Predicție (scrisă acum, 30 %): pagini de 64 KiB scurtează v9n qkv @100k cu **3–10 %**; sub 2 % → ideea se închide.
- Recomandarea mea: **nu acum.** Întâi verdictul I3: `mm_s8_v9n_nt` citește de 4 ori mai puțini octeți și atinge de 4 ori mai puține
  pagini, deci nici el nu le desparte; dar dacă iese mult peste socoteala lui (§2.5 din `docs/C-169_I3_MM_S8_V9.md`) fără o altă
  explicație pe listare, proba (2) devine primul candidat.

## (b) Cât din pasul de ~109 ms e în afara programelor (419 lansări)?

- MĂSURAT (os-392): 6 lansări lipite într-una au scurtat pasul cu ~26 µs → **~4,3 µs pe lansare**; cea mai mică lansare măsurată
  la generare: 3,87 µs (os-346), cu tot cu puținul ei lucru (`docs/C-157_PROGRAM_PERSISTENT.md`).
- DEDUS: 419 × (3,9…4,3) µs = **1,6–1,8 ms = 1,5–1,7 %** din 109 ms. Același calcul pe os-431 (483 de lansări, 255,9 ms) dăduse
  0,8 % și se potrivise (P2, CORECTĂ).
- **Sub pragul de 3 % cerut de C-169 → ideea „programului care nu se oprește” se închide pentru antrenare.** Rămâne deschisă la
  generare (acolo golurile sunt ~31 % din placă, P5 CORECTĂ) — altă lucrare, nu C-169.
- Ce nu e în cifra asta: cozile valurilor (blocuri care așteaptă ultimul val al unei lansări) sunt **în interiorul** programelor și
  le măsoară deja alegerea lat / îngust (P3n–P3p). O lansare dublă dX + dW (`docs/C-157_PROGRAM_PERSISTENT.md`, P4) le-ar atinge,
  nu un program persistent.
- Rezervă: costul de 4,3 µs e măsurat pe nucleul din os-392; dacă OS-ul a schimbat de atunci calea de lansare (semafoare, golirea
  jurnalului), cifra poate diferi. O verificare ieftină, fără nimic nou pentru placă: diferența dintre ceasul plăcii pe tot pasul și
  suma timpilor `kt` ai celor 419 programe, din profilul pe care OS-ul îl tipărește deja (dacă îl tipărește pe lot 6).

## Surse
Codul nostru (`crates/nvidia-ga104/src/mmu.rs`), cifrele noastre de pe placă (os-346, os-392, os-431, os-517, os-523), antetele
NVIDIA MIT (`dev_mmu.h`, deja folosite). Nimic copiat.
