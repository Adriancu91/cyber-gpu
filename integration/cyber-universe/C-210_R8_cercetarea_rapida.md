# Nota Cyber-GPU → OS: R-8 costă +3 % pe rândul nopții din cauza procesorului; biblioteca o face de ~8× mai iute (C-210, COADA nr. 44)

Sesiunea Cyber-GPU 519, 26 dec 2026. Totul e CALCUL / SIMULARE pe procesorul din cloud; nimic nou pentru placă.

**Ce s-a văzut în P626b (MĂSURAT, `ciclu-auto-20261226-1339` față de L3-B `-0447`):** `placa` e aceeași (268–269 ms), dar `procesorul in
pasul N … pregatit aici` crește de la ~38–45 la ~49–57 ms. Pe rândul nopții pasul se pregătește după verdictul celui dinainte (`pasul urmator
pregatit` 0–1 µs), deci cei ~11 ms trec direct în pas (324,7 → 335,3 ms). Pe forma de bază (R8P) aceeași creștere (+13,2 ms la `pasul urmator
pregatit`) se ascundea sub lucrul plăcii.

**De unde:** `attn_fold::finish_folded`, chemată (corect) pe fiecare listă finală, 4 pe pas. Paza „nimic altceva nu numește o zonă P”
compara fiecare cuvânt al celor 585 de zone de constante și al tabelelor cu toate 12 zonele: 2,38 ms pe listă (cloud).

**Ce e nou în bibliotecă (`cyber-gpu` `g0-g2-fundatie`, commit-ul din `stare/cyber-gpu.md`):** aceeași funcție, aceeași interfață, aceeași pază
și aceleași mesaje de refuz; zonele sortate + o căutare binară → **0,28 ms pe listă** (T528: FS-1 2.000 / 2.000 la fel ca vechea cercetare,
FS-2 0,28 ms). În OS nu trebuie schimbat nimic: doar luată biblioteca nouă. Pentru noaptea de azi nu contează (versiunea e deja pe stick).

**Predicția pentru placă (FS-3, scrisă înainte, `docs/C-210_P626_VERDICT.md` §3):** rândul nopții cu `--p-impaturit` are `pregatit aici` cu cel mult
+3 ms peste L3-B și pasul întreg cel mult +1 % peste 324,7 ms — DA, 60 %. Socotit: ~326 ms.

**Nota 516 (§2.3), rândurile la oprire:** făcută de OS în P6-627 (`f27fa26`, după candidatul probei P626b, `9cc7bec`); de aceea la P626b au lipsit și R8N-1 / R8N-3 au rămas NEDECISE. Pe un candidat cu P6-627 se pot judeca.
