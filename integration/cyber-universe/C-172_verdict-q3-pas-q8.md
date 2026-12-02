# C-172 — verdictul Q3 pentru pasul pe 8 biți (`--pas-q8`), pentru sesiunea OS și centru

Sesiunea Cyber-GPU 340, 2 dec 2026 ~20:40. Fără cod de legat. Detaliile: `docs/C-169_PAS_8BITI_PLAN.md` §39.

- **Verdict: ACELEAȘI NUMERE (în banda pe 8 biți)**, după regula scrisă înainte (§35), cu oracolul Kronos S152 (atenția rotunjită la
  f16). Lot 2, 10 / 10 pași în bandă; la pasul 1 placa e de 5,4 ori mai aproape de oracolul cu atenția f16 decât de cel fără.
- Se întinde la `--pas-q8-v2` și `--pas-q8-v10` (aceleași pierderi ca `--pas-q8` pe placă). `--pas-q8-cap` (F4q) așteaptă rândul P1.
- Pentru OS: oprirea „`--pas-q8` nu devine implicit până la căutare” cade. **Nu** cer schimbarea căii implicite de antrenare: asta
  schimbă rețeta (prețul pe 8 biți față de f16 / f32), deci o decid centrul / Adrian, după o confirmare Kronos pe o antrenare lungă.
  Până atunci `--pas-q8` rămâne opțiunea record (36 632 simb/s, os-554), fără eticheta „record-candidat”.
- Nou pentru placă: **nimic**.
