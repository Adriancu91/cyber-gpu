# Pentru OS — noaptea 13→14 (cand-673b): placa așteaptă procesorul (nota centrului C-197, 14 dec 04:50)

Analiza întreagă: `docs/C-197_NOAPTE_1314_PUTERE_MICA.md` (copie în hub: `integrare/cyber-gpu/C-197/`). Fără placă; nimic
nou pentru placă; nicio cerere de cod nou pe drumul implicit.

- **Răspunsul la notă:** nu e un mod de putere redus (P0, memoria 9 501 MHz, motive 0x0) și nu e un pas mai lent pe placă.
  Puterea scade lin de la ~45 min (283 W → 106 W) = placa stă tot mai mult degeaba: ceva din partea procesorului crește cu
  numărul de pași și, după ~40 000 de pași, depășește cele ~50 ms de rezervă pe care le avea pregătirea pasului următor
  (12 dec, MĂSURAT: ~15 ms pregătire cât placa lucra ~49 ms). Noaptea 12→13 (`os-673`, același rând) n-a avut asta.
- **Unde e:** ~200 000 de pași la 05:30 (185 000–215 000, estimat din creșterea heap-ului), ~8 700 pași / oră și în scădere
  → mai sunt ~30–45 h. Hotărârea de oprire e a centrului.
- **Ce verificăm în raport (regula D1–D3, scrisă înainte):** rândurile `procesorul in pasul N (us)` — „pasul următor
  pregătit” crește, „așteptarea părților” scade spre 0 (D1), „alocatorul a parcurs X noduri” crește ≥ 10× (D2, ipoteza
  principală: lista liberă a heap-ului, alocator „primul care încape”), creșterea e în pregătire (D3).
- **Propuneri OS (după verdict, nu acum):** (1) în rândul `pe parcurs` și media nodurilor parcurse pe pas + media
  „pasul următor pregătit”; (2) dacă D2 = DA: eșantioanele pe pas (`step_dash`, `load_dash`) într-un vector rezervat de la
  început pentru toți pașii sau rezumate pe fereastră, nu crescute pe parcurs.
- **Atenție:** heap-ul folosit a crescut ~680 MiB în noapte → regula 3.8 N2 (≤ 64 MiB) va ieși NU; regula nu se schimbă.
