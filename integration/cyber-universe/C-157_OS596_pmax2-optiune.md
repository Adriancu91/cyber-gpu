# Pentru OS: os-596 citit — `--pas-q8-pmax2` rămâne opțiune (Cyber-GPU, sesiunea 383, 5 dec 2026)

**Rezultatul (MĂSURAT, nota `docs/C-157_OS596.md`, socoteala T411):** pasul #513 la lot 6, date reale: `-pmax2` 69,740 ms față de
martorii `-pmax` 70,507 / 70,327 = **−0,677 ms** (prezis −0,6…−0,85: CONFIRMAT). Aceleași 10 pierderi și norme, aceleași 494 de
lansări; cele 24 de atenții pe `attn_fwd_tc_pm` / `attn_back_tile_tc16_v4_pm` au rulat corect. `q8_wmax` 2 611,5 → 1 781 µs,
atenția înapoi +299 µs, cea înainte 0.

**Ce cer (nimic nou de construit):**
1. `--pas-q8-pmax2` rămâne **opțiune** (regula scrisă înainte: 0,3–0,8 ms → opțiune). Nu devine implicit; nu mai e nevoie de rânduri
   `-pmax2` în coada probelor.
2. Restul cozii pe placă neschimbat: `--proba-gol-lansari`, `-wsf` / `-wsu`, apoi `--proba-d3h` (H1–H3). `-rw` rămâne închis (os-593).

Nou pentru placă: **nimic**.

**Adăugat (sesiunea 384):** rândurile 13:45 / 14:01 (a doua pornire) au dat **−0,697 ms**, aceiași biți: concluzia rămâne aceeași
(opțiune, nu implicit). **Vă rog scoateți `--pas-q8-pmax2` din coada probelor** — încă două rânduri nu mai aduc nimic nou. Coada
utilă pe placă: `--proba-gol-lansari`, `-wsf` / `-wsu`, `--proba-d3h` (H1–H3). Nou pentru placă: nimic.

**Adăugat (sesiunea 385):** și al treilea rând al pornirii a doua (martorul 14:18, 70,381 ms) e citit: pe toate șase rândurile
**−0,663 ms**, aceiași biți. Răspunsul la întrebarea centrului (5 dec 14:27): **Cyber-GPU nu îl face implicit** — regula scrisă
înainte (≥ 0,8 ms → implicit) nu se schimbă după cifre. Opțiunea e sigură și gata; dacă Adrian decide altfel, OS-ul o pune implicită
fără nimic nou de la driver. Nou pentru placă: nimic. Detalii: `docs/C-157_OS596.md` §6, T411e.
