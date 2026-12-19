# Coin-margined ledger: value, hedge delta, perp accounting, attribution

Implemented in `src/volsurface/ledger.py` and `src/volsurface/attribution.py`.

## Conventions

- `S` is the spot index (USD per coin). Options are inverse: premium in coin, `C_coin = C_usd(F, K, T, σ)/F`
  (Black-76, r = 0). `qty` is in coin (1 option = 1 unit of underlying), negative for a short.
- `F_of(expiry, S) -> F` gives the forward of an expiry as a function of spot. The closed-form delta assumes a
  constant annualized basis over the bump, `F = S·e^{bT}`, so `dF/dS = F/S`. The caller builds `F_of` for the
  current time (it closes over `t`).
- `iv_of(instrument) -> σ` is sticky-strike: σ does not move with S.
- `t` is a UTC `pd.Timestamp`; `T = (expiry − t)/(365·86400 s)`. At `T ≤ 0` an option is worth its intrinsic
  value `max(±(F − K), 0)` (settlement), and its delta is the intrinsic step.
- The perp is USD-sized: `perp_contracts` is USD face (negative = short), `perp_entry` the average entry price.
  It is marked at spot `S`; the perp/spot basis and funding are ignored.

## Value function

```
value_usd = S·( coin_balance + Σ qty_i·C_usd,i(F_i)/F_i + perp_contracts·(1/perp_entry − 1/S) )
          = S·coin_balance + Σ qty_i·C_usd,i(F_i)·(S/F_i) + perp_contracts·(S/perp_entry − 1)
```

## Hedge delta (closed form)

Differentiate term by term with `F_i = S·g_i`, `g_i = e^{b T_i}` constant in S, so `S/F_i = 1/g_i` is constant:

- coin balance: `d(S·c)/dS = c`.
- option i: `d/dS[qty·C_usd(F_i)/g_i] = qty·(1/g_i)·Δ_i·dF_i/dS = qty·(1/g_i)·Δ_i·g_i = qty·Δ_i`, where
  `Δ_i = ∂C_usd/∂F` is the Black-76 delta. The `S/F` factor and `dF/dS` cancel exactly.
- perp: `d/dS[P·(S/e − 1)] = P/e`.

```
hedge_delta = coin_balance + Σ qty_i·Δ_i + perp_contracts/perp_entry        (units: coin)
```

The coin premium enters through `coin_balance`: a short straddle that sold for `p` coin and is otherwise
Black-76-flat still has delta `+p`. Checked by central finite difference (±0.01% of S) in `tests/test_ledger.py`.
If `F_of` does not have the constant-basis form, the closed form is only approximate (the FD test uses
`F = S·e^{bT}` with `b ≠ 0`).

## Perp trades and `contracts_to_neutralize`

`trade_perp(pos, dc, price, fee_usd)` with old contracts `c₀`, entry `e₀`. Let `closed` be the part of `dc` that
offsets the old position, signed like `c₀`: `closed = sign(c₀)·min(|c₀|, |dc|)` if `dc` opposes `c₀`, else 0.
Then `kept = c₀ − closed`, `opened = dc + closed`, `c₁ = c₀ + dc` and

```
coin_balance += closed·(1/e₀ − 1/price) − fee_usd/price
e₁ = c₁ / (kept/e₀ + opened/price)          (e₁ = e₀ if c₁ = 0)
```

This one formula gives the three cases: adding in the same direction (`kept = c₀`, `opened = dc`) gives the
harmonic average `(c₀+dc)/(c₀/e₀ + dc/price)`; reducing (`opened = 0`) books the realized coin P&L and keeps `e₀`;
flipping (`kept = 0`) closes the old leg and opens the rest at `price`.

**Value continuity** (fee = 0, `price = S`). In every case the coin exposure `c₁/e₁ + realized coin` equals
`c₀/e₀ + dc/S`, and the USD value of perp + realized is `S·(that) − c₁ = S·c₀/e₀ + dc − c₀ − dc = c₀(S/e₀ − 1)`:
unchanged. Differentiating the same identity, a trade of `dc` at `S` changes `hedge_delta` by exactly `dc/S`. Hence

```
contracts_to_neutralize(delta, S) = −delta·S
```

exactly (not a 1/entry approximation), because a reduction's realized coin carries the `1/S` exposure that the
kept leg at `e₀` lacks. The fee debit `fee_usd/price` coin shifts delta by `−fee_usd/S`; that is ignored.

## Attribution identity (`attribution.step`)

One step at a fixed position from `(S₀, F₀, σ₀, t₀)` to `(S₁, F₁, σ₁, t₀+dt)`. Per option, with `ρ = S/F` the
coin→USD conversion of the option mark, Black-76 greeks at the start (`Δ, Γ, Θ, V, Vanna = ∂²C/∂F∂σ,
Volga = ∂²C/∂σ²`; Θ is the long's `∂C/∂t` per year, negative; V per unit σ), `ΔF = F₁ − F₀`, `Δσ = σ₁ − σ₀`,
dt in years. The second-order Taylor value of the USD price is

```
Taylor = C₀ + Δ·ΔF + ½Γ·ΔF² + Θ·dt + V·Δσ + Vanna·ΔF·Δσ + ½Volga·Δσ²
```

(with `ΔF, Δσ ~ ε` and `dt ~ ε²` this is every term of order ≤ 2). Each piece, times `qty·ρ₀`, is a key:
`delta, gamma, theta, vega, vanna, volga`. Then

```
carry    = Σ qty·C₀·(ρ₁ − ρ₀)                                  (conversion drift, ≈ C·ρ·b·dt: second order)
residual = Σ qty·[ C₁·ρ₁ − ρ₀·Taylor − C₀·(ρ₁ − ρ₀) ]         (computed directly)
         = Σ qty·[ ρ₀·(C₁ − Taylor) + (ρ₁ − ρ₀)·(C₁ − C₀) ]     (both third order)
hedge    = (coin_balance + perp_contracts/perp_entry)·(S₁ − S₀)
total    = value_usd(end) − value_usd(start)
```

`delta` (the options' first-order term) is its own key; `hedge` is only the perp and coin-balance revaluation,
both exactly linear in S in USD. For a book hedged at the start of the step with `F = S` they cancel:
`delta + hedge = hedge_delta·ΔS = 0`, so the discrete-hedge error is carried by the second-order terms. The identity

```
total = delta + gamma + theta + vega + vanna + volga + carry + residual + hedge
```

holds exactly in algebra and is checked to 1e-9 USD. Because the identity alone cannot catch a wrong greek, a
scaling test shrinks `ΔS, Δσ` by ε and `dt` by ε² at basis b = 0.08 and checks the residual falls ~1000× per 10×
in ε (observed ratios 0.97e-3 to 1.00e-3, with Δσ = 0 and Δσ ≠ 0). The residual is then the third-order Taylor
remainder, plus the jump to intrinsic on a step that reaches expiry.

**Sign convention.** For a short (`qty < 0`): `gamma = qty·½ΓΔF² < 0` and `theta = qty·Θ·dt > 0`. Since the
Black-76 theta is `Θ = −½ΓF²σ_imp²`, theta for a short is `+½ΓF²σ_imp²·dt`, and the expected sum per step is
`½ΓF²(σ_imp² − σ_real²)·dt` (a gain when implied > realized). The planted-GBM tests check this.
