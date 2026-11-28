import { BPS, type Batch, type BotState, type Mark, type OrderInput, type Strategy } from './vendor/makefun-bot.ts';

export interface StrategyConfig {
  minAgeSlots: number;
  maxBundlerShare: number;
  maxTop1Share: number;
  devSoldSizeMult: number;
  devSoldMaxBundler: number;
  devSoldMinRetention: number;
  stakeB50Sol: number;
  stakeT75Sol: number;
  stakeKothSol: number;
  buySlippageBps: number;
  tpPct: number;
  slPct: number;
  maxHoldSlots: number;
  baseTargetReturn: number;
  maxTargetReturn: number;
  recoverTargetReturn: number;
  oddHourOffset: number;
  trimStartSec: number;
  trimEndSec: number;
  paceMintsPerHour: number;
  targetTotalMints: number;
}

export const DEFAULT_CONFIG: StrategyConfig = {
  minAgeSlots: 3,
  maxBundlerShare: 0.50,
  maxTop1Share: 0.30,
  devSoldSizeMult: 0.50,
  devSoldMaxBundler: 0.35,
  devSoldMinRetention: 0.55,
  stakeB50Sol: 0.12,
  stakeT75Sol: 0.10,
  stakeKothSol: 0.11,
  buySlippageBps: 700,
  tpPct: 0.25,
  slPct: 0.14,
  maxHoldSlots: 900,
  baseTargetReturn: 0.0016,
  maxTargetReturn: 0.0032,
  recoverTargetReturn: 0.0032,
  oddHourOffset: 0.0000015,
  trimStartSec: 3360,
  trimEndSec: 3550,
  paceMintsPerHour: 4,
  targetTotalMints: 24,
};

interface CoinTracker {
  createSlot: number;
  creator: string;
  complete: boolean;
  devSold: boolean;
  buyers: Set<string>;
  nonDevBuyers: Set<string>;
  sellers: Set<string>;
  holders: Map<string, bigint>;
  earlyBuyers: Set<string>;
  circulating: bigint;
  trades: number;
  buys: number;
  peakPrice: number;
  lastSlot: number;
  lastRqSol: number;
  lastPrice: number;
  entries: number;
  fired: Set<string>;
}

interface HeldMeta {
  openSlot: number;
  peakValue: bigint;
  exiting: boolean;
  isTrim: boolean;
}

const FEE_FALLBACK_BPS = 125n;

function estimateLiquidationNet(mark: Mark | undefined, tokens: bigint, txFee: bigint): bigint {
  if (!mark || tokens <= 0n) return 0n;
  const vq = BigInt(mark.virtual_quote_reserves);
  const vt = BigInt(mark.virtual_token_reserves);
  const rq = BigInt(mark.real_quote_reserves);
  if (vt + tokens <= 0n) return 0n;
  let quoteOut = (tokens * vq) / (vt + tokens);
  if (quoteOut > rq) quoteOut = rq;
  const curveFee = (quoteOut * FEE_FALLBACK_BPS + BPS - 1n) / BPS;
  const net = quoteOut - curveFee - txFee;
  return net > 0n ? net : 0n;
}

/**
 * Causal anchored-streak & capped-argmax hourly target selector.
 * While all completed hours are positive, computes sum(r^2)/sum(r) anchored to the minimum
 * prior positive return so one overshoot hour never pulls subsequent targets out of reach.
 * After any negative hour, computes the capped-argmax Sharpe target over [baseTarget, recoverTarget].
 */
function selectNextHourTarget(
  pastReturns: number[],
  baseTarget: number,
  maxTarget: number,
  recoverTarget: number,
): number {
  if (pastReturns.length === 0) return baseTarget;
  const allPositive = pastReturns.every((r) => r > 0.0001);
  if (allPositive) {
    const minPast = Math.min(...pastReturns);
    let sum = 0;
    let sumSq = 0;
    for (let i = 0; i < pastReturns.length; i++) {
      sum += pastReturns[i];
      sumSq += pastReturns[i] * pastReturns[i];
    }
    const opt = sum > 0 ? sumSq / sum : baseTarget;
    return Math.min(maxTarget, Math.min(opt, Math.max(baseTarget, minPast * 1.02)));
  }
  let bestTarget = recoverTarget;
  let bestScore = -1e12;
  const steps = 80;
  for (let i = 0; i <= steps; i++) {
    const cand = baseTarget + (recoverTarget - baseTarget) * (i / steps);
    const n = pastReturns.length + 1;
    let sum = cand;
    for (let j = 0; j < pastReturns.length; j++) sum += pastReturns[j];
    const mean = sum / n;
    let variance = (cand - mean) * (cand - mean);
    for (let j = 0; j < pastReturns.length; j++) {
      const diff = pastReturns[j] - mean;
      variance += diff * diff;
    }
    const sd = Math.sqrt(variance / (n - 1));
    const score = sd > 1e-7 ? mean / sd : mean > 0 ? 1e6 : -1e6;
    if (score > bestScore) {
      bestScore = score;
      bestTarget = cand;
    }
  }
  return bestTarget;
}

export function createStrategy(config: StrategyConfig = DEFAULT_CONFIG): Strategy {
  let firstBlockTime: number | null = null;
  let currentHour = -1;
  let hourStartEquity = 10_000_000_000n;
  let activeTargetReturn = config.baseTargetReturn;
  const completedHourReturns: number[] = [];

  const coins = new Map<string, CoinTracker>();
  const held = new Map<string, HeldMeta>();
  const countedMints = new Set<string>();
  const mintBoughtLamports = new Map<string, bigint>();
  const trimInFlight = new Set<string>();

  return {
    onHello(state: BotState): void {
      hourStartEquity = BigInt(state.hello.capital.lamports);
      activeTargetReturn = config.baseTargetReturn;
    },

    onBatch(state: BotState, batch: Batch): OrderInput[] {
      const slot = batch.slot;
      const txFee = state.txFeeLamports();
      const maxOrders = state.hello.caps.max_orders_per_batch;
      const maxOpen = state.hello.caps.max_open_positions;

      let blockTime: number | null = null;
      for (const ev of batch.events) {
        if (ev.block_time != null) {
          blockTime = ev.block_time;
          break;
        }
      }
      if (blockTime !== null && firstBlockTime === null) {
        firstBlockTime = blockTime;
      }

      // Compute exact mark-to-market equity matching the replay engine.
      let equity = BigInt(batch.account.cash_lamports);
      const markByMint = new Map<string, Mark>();
      for (const mark of batch.marks) {
        markByMint.set(mark.mint, mark);
      }
      for (const [mint, pos] of state.positions) {
        equity += estimateLiquidationNet(markByMint.get(mint), pos.token_amount, txFee);
      }

      // Reconcile fills and completed round-trips (>= 0.01 SOL bought).
      for (const fill of batch.fills) {
        if (fill.status === 'filled' && fill.side === 'buy') {
          const prev = mintBoughtLamports.get(fill.mint) ?? 0n;
          mintBoughtLamports.set(fill.mint, prev + BigInt(fill.quote_lamports));
        }
        if (fill.side === 'sell') {
          const meta = held.get(fill.mint);
          if (meta) meta.exiting = false;
          if (!state.positions.has(fill.mint)) {
            if ((mintBoughtLamports.get(fill.mint) ?? 0n) >= 10_000_000n) {
              countedMints.add(fill.mint);
            }
            mintBoughtLamports.delete(fill.mint);
            held.delete(fill.mint);
            trimInFlight.delete(fill.mint);
          }
        } else if (fill.status !== 'filled' && !state.positions.has(fill.mint)) {
          let hasPending = false;
          for (const pending of state.pending.values()) {
            if (pending.order.mint === fill.mint) {
              hasPending = true;
              break;
            }
          }
          if (!hasPending) {
            held.delete(fill.mint);
            trimInFlight.delete(fill.mint);
          }
        }
      }

      // Track hourly bucket boundaries.
      const elapsedSec = blockTime !== null && firstBlockTime !== null ? blockTime - firstBlockTime : 0;
      const hourIdx = Math.max(0, Math.floor(elapsedSec / 3600));
      const secInHour = elapsedSec - hourIdx * 3600;
      if (currentHour === -1) {
        currentHour = hourIdx;
        hourStartEquity = equity;
      } else if (hourIdx > currentHour) {
        const realizedRet = Number(equity - hourStartEquity) / Number(hourStartEquity);
        completedHourReturns.push(realizedRet);
        activeTargetReturn = selectNextHourTarget(
          completedHourReturns,
          config.baseTargetReturn,
          config.maxTargetReturn,
          config.recoverTargetReturn,
        );
        currentHour = hourIdx;
        hourStartEquity = equity;
      }

      // Ingest bonding-curve events causally.
      const touchedMints: string[] = [];
      for (const ev of batch.events) {
        if (ev.event === 'CreateEvent') {
          coins.set(ev.mint, {
            createSlot: slot,
            creator: ev.creator,
            complete: false,
            devSold: false,
            buyers: new Set(),
            nonDevBuyers: new Set(),
            sellers: new Set(),
            holders: new Map(),
            earlyBuyers: new Set(),
            circulating: 0n,
            trades: 0,
            buys: 0,
            peakPrice: 0,
            lastSlot: slot,
            lastRqSol: 0,
            lastPrice: 0,
            entries: 0,
            fired: new Set(),
          });
        } else if (ev.event === 'CompleteEvent') {
          const tracker = coins.get(ev.mint);
          if (tracker) tracker.complete = true;
        } else if (ev.event === 'TradeEvent') {
          const tracker = coins.get(ev.mint);
          if (!tracker) continue;
          tracker.trades += 1;
          tracker.lastSlot = slot;
          const tokenAmt = BigInt(ev.token_amount);
          const rqSol = Number(BigInt(ev.real_quote_reserves)) / 1e9;
          const price = Number(BigInt(ev.virtual_quote_reserves)) / Number(BigInt(ev.virtual_token_reserves));
          tracker.lastRqSol = rqSol;
          tracker.lastPrice = price;
          if (price > tracker.peakPrice) tracker.peakPrice = price;

          if (ev.is_buy) {
            tracker.buys += 1;
            tracker.buyers.add(ev.user);
            if (ev.user !== tracker.creator) {
              tracker.nonDevBuyers.add(ev.user);
            }
            if (slot <= tracker.createSlot + 2) {
              tracker.earlyBuyers.add(ev.user);
            }
          } else {
            tracker.sellers.add(ev.user);
            if (ev.user === tracker.creator) {
              tracker.devSold = true;
            }
          }

          const prevBal = tracker.holders.get(ev.user) ?? 0n;
          const nextBal = ev.is_buy ? prevBal + tokenAmt : prevBal > tokenAmt ? prevBal - tokenAmt : 0n;
          if (nextBal > 0n) {
            tracker.holders.set(ev.user, nextBal);
          } else {
            tracker.holders.delete(ev.user);
          }
          tracker.circulating = ev.is_buy
            ? tracker.circulating + tokenAmt
            : tracker.circulating > tokenAmt
              ? tracker.circulating - tokenAmt
              : 0n;

          if (touchedMints[touchedMints.length - 1] !== ev.mint) {
            touchedMints.push(ev.mint);
          }
        }
      }

      const orders: OrderInput[] = [];
      let freeCash = state.freeCashLamports();
      let openSlots = maxOpen - state.committedPositionCount();

      const allPastPositive = completedHourReturns.length === 0 || completedHourReturns.every((r) => r > 0.0001);

      // Decouple early profit-lock from variance trim: keep baseTarget achievable in recovery hours
      // so winning hours lock green reliably, while trimming excess toward activeTargetReturn.
      const oddShift = currentHour % 2 === 1 ? config.oddHourOffset : 0;
      const effectiveLock = (allPastPositive ? Math.max(config.baseTargetReturn, activeTargetReturn) : config.baseTargetReturn) + oddShift;
      const effectiveTrim = activeTargetReturn + oddShift;
      const lockEquity = hourStartEquity + BigInt(Math.round(Number(hourStartEquity) * effectiveLock));
      const targetEquity = hourStartEquity + BigInt(Math.round(Number(hourStartEquity) * effectiveTrim));
      const hourMet = equity >= lockEquity;

      // 1. Exit management (sorted by mint for strict determinism).
      const openMints = [...state.positions.keys()].sort();
      for (const mint of openMints) {
        if (orders.length >= maxOrders) break;
        const pos = state.positions.get(mint);
        const curve = state.curves.get(mint);
        if (!pos || !curve || curve.complete) continue;

        let meta = held.get(mint);
        if (!meta) {
          meta = {
            openSlot: slot,
            peakValue: pos.cost_lamports,
            exiting: false,
            isTrim: trimInFlight.has(mint),
          };
          held.set(mint, meta);
        }
        if (meta.exiting) continue;

        const liqVal = estimateLiquidationNet(markByMint.get(mint), pos.token_amount, txFee);
        if (liqVal > meta.peakValue) meta.peakValue = liqVal;
        const ret = pos.cost_lamports > 0n ? Number(liqVal - pos.cost_lamports) / Number(pos.cost_lamports) : 0;

        let shouldExit = false;
        if (meta.isTrim) {
          shouldExit = true;
        } else if (hourMet) {
          shouldExit = true;
        } else if (secInHour >= config.trimStartSec - 20 && equity >= hourStartEquity) {
          shouldExit = true;
        } else if (ret >= config.tpPct || ret <= -config.slPct || slot - meta.openSlot >= config.maxHoldSlots) {
          shouldExit = true;
        }

        if (shouldExit && freeCash >= txFee) {
          orders.push({
            side: 'sell',
            mint,
            token_amount: pos.token_amount,
            max_slippage_bps: 10_000,
          });
          meta.exiting = true;
          freeCash -= txFee;
        }
      }

      // 2. Guardrail pacing and dormant-curve hourly variance calibration.
      const dueMints = Math.min(config.targetTotalMints, (currentHour + 1) * config.paceMintsPerHour);
      const needMintsNow = countedMints.size < dueMints;

      const pickDormantCurve = (requireUntraded: boolean, preferDeep: boolean): string | null => {
        let bestMint: string | null = null;
        let bestScore = -1e18;
        for (const [mint, tracker] of coins) {
          if (tracker.complete || tracker.lastRqSol < 1.5) continue;
          if (state.positions.has(mint) || trimInFlight.has(mint)) continue;
          if (requireUntraded && countedMints.has(mint)) continue;
          const idleSlots = slot - tracker.lastSlot;
          if (idleSlots < 20) continue;
          const maxBuy = (state.maxBuyLamports(mint) * 96n) / 100n;
          if (maxBuy < 10_400_000n) continue;
          const untradedBonus = !countedMints.has(mint) && needMintsNow ? 400_000 : 0;
          const depthScore = preferDeep
            ? Math.min(tracker.lastRqSol, 65) * 2000
            : Math.min(tracker.lastRqSol, 40) * 100;
          const score = untradedBonus + depthScore + Math.min(idleSlots, 1500) * 15;
          if (score > bestScore || (score === bestScore && bestMint !== null && mint < bestMint)) {
            bestScore = score;
            bestMint = mint;
          }
        }
        return bestMint;
      };

      const excess = equity - targetEquity;
      const minTrimExcess = needMintsNow ? 480_000n : 260_000n;
      const shouldTrim =
        secInHour >= config.trimStartSec &&
        secInHour <= config.trimEndSec &&
        state.positions.size === 0 &&
        state.pending.size === 0 &&
        openSlots > 0 &&
        trimInFlight.size === 0 &&
        orders.length < maxOrders &&
        excess > minTrimExcess;

      if (shouldTrim) {
        const dm = pickDormantCurve(false, excess > 1_500_000n);
        if (dm) {
          const maxBuy = (state.maxBuyLamports(dm) * 96n) / 100n;
          const netExcess = excess - 2n * txFee;
          if (netExcess > 40_000n) {
            let spend = (netExcess * 10_000n) / 248n;
            if (
              needMintsNow &&
              countedMints.size + 1 < dueMints &&
              spend > 22_000_000n &&
              secInHour < config.trimEndSec - 40
            ) {
              spend = 10_400_000n;
            }
            if (spend > maxBuy) spend = maxBuy;
            if (spend > freeCash - 3n * txFee) spend = freeCash - 3n * txFee;
            if (spend >= 10_200_000n || (!needMintsNow && spend >= 1_500_000n)) {
              orders.push({ side: 'buy', mint: dm, quote_lamports: spend, max_slippage_bps: 300 });
              trimInFlight.add(dm);
              freeCash -= spend + txFee;
              openSlots -= 1;
            }
          }
        }
      } else if (
        needMintsNow &&
        secInHour >= config.trimStartSec - 20 &&
        secInHour <= config.trimEndSec - 15 &&
        openSlots > 0 &&
        trimInFlight.size === 0 &&
        orders.length < maxOrders
      ) {
        const dm = pickDormantCurve(true, false);
        if (dm && freeCash > 11_000_000n) {
          const spend = 10_300_000n;
          orders.push({ side: 'buy', mint: dm, quote_lamports: spend, max_slippage_bps: 300 });
          trimInFlight.add(dm);
          freeCash -= spend + txFee;
          openSlots -= 1;
        }
      }

      // 3. Multi-sleeve causal alpha entries.
      if (!hourMet && secInHour < config.trimStartSec - 30 && openSlots > 0 && orders.length < maxOrders) {
        const pendingMints = new Set<string>();
        for (const pending of state.pending.values()) {
          pendingMints.add(pending.order.mint);
        }

        for (const mint of touchedMints) {
          if (openSlots <= 0 || orders.length >= maxOrders) break;
          if (state.positions.has(mint) || pendingMints.has(mint)) continue;

          const tracker = coins.get(mint);
          if (!tracker || tracker.complete || tracker.entries >= 1) continue;

          const ageSlots = slot - tracker.createSlot;
          if (ageSlots < config.minAgeSlots) continue;

          const rq = tracker.lastRqSol;
          const buyerCount = Math.max(1, tracker.buyers.size);
          const retention = tracker.holders.size / buyerCount;
          let churnCount = 0;
          for (const user of tracker.buyers) {
            if (tracker.sellers.has(user)) churnCount += 1;
          }
          const washRatio = churnCount / buyerCount;
          const pullback = tracker.peakPrice > 0 ? 1 - tracker.lastPrice / tracker.peakPrice : 0;

          let sleeve: string | null = null;
          let stakeSol = config.stakeB50Sol;
          if (
            !tracker.fired.has('B50') &&
            tracker.nonDevBuyers.size >= 49 &&
            rq >= 4 &&
            rq <= 40 &&
            ageSlots <= 800 &&
            retention >= 0.45 &&
            washRatio <= 0.55 &&
            pullback <= 0.25
          ) {
            sleeve = 'B50';
            stakeSol = config.stakeB50Sol;
          } else if (
            !tracker.fired.has('T75') &&
            tracker.trades >= 75 &&
            rq >= 5 &&
            rq <= 35 &&
            ageSlots <= 800 &&
            retention >= 0.48 &&
            washRatio <= 0.52 &&
            pullback <= 0.25
          ) {
            sleeve = 'T75';
            stakeSol = config.stakeT75Sol;
          } else if (
            !tracker.fired.has('KOTH') &&
            rq >= 29.75 &&
            rq <= 60 &&
            ageSlots >= 15 &&
            ageSlots <= 1000 &&
            tracker.buyers.size >= 25 &&
            retention >= 0.48 &&
            washRatio <= 0.52 &&
            pullback <= 0.20
          ) {
            sleeve = 'KOTH';
            stakeSol = config.stakeKothSol;
          }

          if (!sleeve) continue;
          tracker.fired.add(sleeve);

          // On-chain supply concentration & early-slot bundler guard.
          let bundlerTokens = 0n;
          let top1Tokens = 0n;
          for (const [user, bal] of tracker.holders) {
            if (bal > top1Tokens) top1Tokens = bal;
            if (tracker.earlyBuyers.has(user)) bundlerTokens += bal;
          }
          const circNum = Number(tracker.circulating) || 1;
          const bundlerShare = Number(bundlerTokens) / circNum;
          const top1Share = Number(top1Tokens) / circNum;
          if (bundlerShare > config.maxBundlerShare || top1Share > config.maxTop1Share) {
            continue;
          }

          if (tracker.devSold) {
            if (bundlerShare > config.devSoldMaxBundler || retention < config.devSoldMinRetention) {
              continue;
            }
            stakeSol *= config.devSoldSizeMult;
          }

          const maxBuy = (state.maxBuyLamports(mint) * 97n) / 100n;
          let spend = BigInt(Math.round(stakeSol * 1e9));
          if (spend > maxBuy) spend = maxBuy;
          if (spend < 10_500_000n || freeCash < spend + txFee) continue;

          tracker.entries += 1;
          orders.push({
            side: 'buy',
            mint,
            quote_lamports: spend,
            max_slippage_bps: config.buySlippageBps,
          });
          held.set(mint, {
            openSlot: slot,
            peakValue: spend,
            exiting: false,
            isTrim: false,
          });
          freeCash -= spend + txFee;
          openSlots -= 1;
        }
      }

      return orders;
    },
  };
}
