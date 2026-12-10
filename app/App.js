import { useCallback, useEffect, useMemo, useState } from 'react';
import { ActivityIndicator, Linking, Pressable, RefreshControl, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import { StatusBar } from 'expo-status-bar';
import AsyncStorage from '@react-native-async-storage/async-storage';

// Plans are published by GitHub Actions to the `plans` branch; backtest reports to the `reports` branch.
const RAW = 'https://raw.githubusercontent.com/cravengine-bot/stock-engine-india';
const URLS = {
  swing: `${RAW}/plans/latest.json`,
  intraday: `${RAW}/plans/intraday_latest.json`,
  report2: `${RAW}/reports/swing/swing2-report.json`,
  report1: `${RAW}/reports/swing/swing-report.json`,
  intraReport: `${RAW}/reports/swing/intraday-report.json`,
};
const C = {
  bg: '#0d1117', card: '#161b22', line: '#262c36', text: '#e6edf3', dim: '#8b949e',
  up: '#3fb950', down: '#f85149', accent: '#e3b341', paper: '#a371f7',
};
const TABS = ['Swing', 'Intraday', 'Record', 'Proof', 'Settings'];

async function getJSON(url) {
  const r = await fetch(`${url}?t=${Date.now()}`);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
const inr = (x) => (x == null ? '–' : `₹${Number(x).toLocaleString('en-IN', { maximumFractionDigits: 2 })}`);
const pct = (x, d = 1) => (x == null ? '–' : `${x > 0 ? '+' : ''}${Number(x).toFixed(d)}%`);

function Card({ children, style }) {
  return <View style={[s.card, style]}>{children}</View>;
}
function Row({ k, v, color }) {
  return (
    <View style={s.row}>
      <Text style={s.k}>{k}</Text>
      <Text style={[s.v, color && { color }]}>{v}</Text>
    </View>
  );
}
function Badge({ text, color }) {
  return <Text style={[s.badge, { borderColor: color, color }]}>{text}</Text>;
}

function size(entry, stop, risk) {
  const per = Math.abs(entry - stop);
  if (!(per > 0) || !(risk > 0)) return null;
  const qty = Math.floor(risk / per);
  return { qty, capital: qty * entry };
}

function SwingTab({ d, risk }) {
  if (!d) return null;
  const sw = d.swing;
  return (
    <>
      <Text style={s.h1}>Swing plan for {d.for_session}</Text>
      <Text style={s.sub}>
        Based on the close of {d.data_date}. {d.rebalance_day ? 'Weekly review day: buys and rank exits below.' : 'Mid-week: only stop exits change today. New buys come on Friday evenings.'}
      </Text>
      <Card>
        <Row k="Nifty" v={d.market.nifty?.toLocaleString('en-IN')} />
        <Row k="Nifty vs 200-day average" v={pct(d.market.nifty_vs_200dma_pct)} color={d.market.nifty_vs_200dma_pct >= 0 ? C.up : C.down} />
        <Row k="Stocks above 50-day average" v={pct(d.market.breadth_pct, 0).replace('+', '')} />
        <Row k="India VIX" v={d.market.vix} />
      </Card>

      <Text style={s.h2}>Buy at the next open ({sw.buy.length})</Text>
      {sw.buy.length === 0 && <Text style={s.sub}>No new buys today.</Text>}
      {sw.buy.map((b) => {
        const z = size(b.close, b.stop, risk);
        return (
          <Card key={b.sym}>
            <View style={s.titleRow}>
              <Text style={s.sym}>{b.sym}</Text>
              <Badge text={`Rank #${b.rank}`} color={C.accent} />
            </View>
            <Text style={s.sub}>{b.industry}</Text>
            <Row k="Last close" v={inr(b.close)} />
            <Row k="Entry" v={`At the open, skip above ${inr(b.entry.max_price)}`} />
            <Row k="Stop (closing basis)" v={`${inr(b.stop)} (−${b.risk_pct}%)`} color={C.down} />
            <Row k="Target 1 / Target 2 (reference)" v={`${inr(b.targets.t1)} / ${inr(b.targets.t2)}`} color={C.up} />
            {z && <Row k={`Qty for ${inr(risk)} risk`} v={`${z.qty} shares · ${inr(z.capital)}`} />}
            <Text style={s.note}>Exit: sell when it leaves the top 50 (checked Fridays) or closes below the stop. {b.targets.note.split('.')[0]}.</Text>
            <Text style={s.note}>Why: 6-month momentum {pct(b.why.mom_6_1, 0)}, 3-month {pct(b.why.mom_3, 0)}, {pct(b.why.hi52, 0)} from 52-week high, {pct(b.why.vs_sec, 0)} vs its industry.</Text>
          </Card>
        );
      })}

      <Text style={s.h2}>Sell at the next open ({sw.sell.length})</Text>
      {sw.sell.length === 0 && <Text style={s.sub}>Nothing to sell.</Text>}
      {sw.sell.map((x) => (
        <Card key={x.sym}><Row k={x.sym} v={x.reason === 'stop' ? 'Closed below stop' : 'Left the top 50'} color={C.down} /></Card>
      ))}

      <Text style={s.h2}>Model portfolio ({sw.holdings.length}/10)</Text>
      {sw.holdings.map((h) => (
        <Card key={h.sym}>
          <View style={s.titleRow}>
            <Text style={s.sym}>{h.sym}</Text>
            <Text style={[s.v, { color: h.pnl_pct >= 0 ? C.up : C.down }]}>{pct(h.pnl_pct)}</Text>
          </View>
          <Row k="Bought" v={`${inr(h.entry)} on ${h.entry_date}`} />
          <Row k="Now / stop" v={`${inr(h.close)} / ${inr(h.stop)}`} />
          <Row k="Rank today" v={h.rank ? `#${h.rank}` : 'outside list'} />
          <Row k="Action" v={h.action} color={h.action === 'HOLD' ? C.text : C.down} />
        </Card>
      ))}
      <Text style={s.note}>{sw.idle_note} Free slots now: {sw.idle_slots}.</Text>

      <Text style={s.h2}>Top 20 ranked today</Text>
      <Card>
        {sw.top20.map((t) => <Row key={t.sym} k={`#${t.rank}  ${t.sym}`} v={t.industry} />)}
      </Card>
    </>
  );
}

function IntradayTab({ d }) {
  if (!d) return <Text style={s.sub}>Intraday paper plans appear after 9:31 AM on market days.</Text>;
  return (
    <>
      <View style={[s.banner, { borderColor: C.paper }]}>
        <Text style={[s.bannerT, { color: C.paper }]}>PAPER ONLY · NOT PROVEN</Text>
        <Text style={s.note}>{d.why_paper}</Text>
      </View>
      <Text style={s.h1}>Stocks in play · {d.session}</Text>
      {d.plans.length === 0 && <Text style={s.sub}>No stock had 2x its usual opening volume today.</Text>}
      {d.plans.map((p) => (
        <Card key={p.sym}>
          <View style={s.titleRow}>
            <Text style={s.sym}>{p.sym}</Text>
            <Badge text={p.side} color={p.side === 'BUY' ? C.up : C.down} />
          </View>
          <Row k="Trigger" v={`${p.side === 'BUY' ? 'above' : 'below'} ${inr(p.entry_trigger)} until ${p.valid_till}`} />
          <Row k="Stop" v={inr(p.stop)} color={C.down} />
          <Row k="Exit" v={p.exit} />
          <Row k="9:15–9:30 range" v={`${inr(p.range_9_15_to_9_30[0])} – ${inr(p.range_9_15_to_9_30[1])}`} />
          <Row k="Opening volume vs usual" v={`${p.rvol15}x`} />
          {p.result && <Row k="Result" v={`${p.result}${p.net_pct != null ? ` · ${pct(p.net_pct, 2)}` : ''}`} color={p.net_pct > 0 ? C.up : C.down} />}
        </Card>
      ))}
      {d.record?.trades ? (
        <Card>
          <Text style={s.h3}>Live paper record since {d.record.since}</Text>
          <Row k="Trades" v={d.record.trades} />
          <Row k="Win rate" v={pct(d.record.win_rate, 0).replace('+', '')} />
          <Row k="Average per trade after costs" v={pct(d.record.avg_net_pct, 3)} color={d.record.avg_net_pct > 0 ? C.up : C.down} />
        </Card>
      ) : null}
    </>
  );
}

function RecordTab({ d, i }) {
  const r = d?.swing?.track_record || {};
  return (
    <>
      <Text style={s.h1}>Live track record</Text>
      <Text style={s.sub}>Every plan published by the engine is kept and checked automatically. Nothing is edited after the fact.</Text>
      <Card>
        <Text style={s.h3}>Swing model portfolio</Text>
        {r.trades ? (
          <>
            <Row k="Closed trades" v={r.trades} />
            <Row k="Win rate" v={pct(r.win_rate, 0).replace('+', '')} />
            <Row k="Average per trade after costs" v={pct(r.avg_net_pct, 2)} color={r.avg_net_pct >= 0 ? C.up : C.down} />
          </>
        ) : <Text style={s.sub}>No closed trades yet. The first positions open after the next Friday review.</Text>}
      </Card>
      <Card>
        <Text style={s.h3}>Intraday (paper)</Text>
        {i?.record?.trades ? (
          <>
            <Row k="Trades" v={i.record.trades} />
            <Row k="Average per trade after costs" v={pct(i.record.avg_net_pct, 3)} color={i.record.avg_net_pct >= 0 ? C.up : C.down} />
          </>
        ) : <Text style={s.sub}>No settled paper trades yet.</Text>}
      </Card>
    </>
  );
}

function ProofTab({ r2, r1, ri }) {
  const best = r2?.results?.RANK10_m20;
  const old = r1?.results?.OLD_replica;
  return (
    <>
      <Text style={s.h1}>Why trust it (or not)</Text>
      <Text style={s.sub}>Walk-forward backtests after Indian trading costs. Models were retrained every quarter using only the past, chosen on 2017–2024, then checked once on 2025–26.</Text>
      {best && (
        <Card>
          <Text style={s.h3}>New swing engine vs Nifty</Text>
          <Row k="2025–26 (unseen) yearly return" v={`${pct(best.holdout.cagr_pct)} vs ${pct(best.holdout.nifty_cagr_pct)}`} color={C.up} />
          <Row k="2017–24 yearly return" v={`${pct(best.dev.cagr_pct)} vs ${pct(best.dev.nifty_cagr_pct)}`} />
          <Row k="Quarters beating Nifty (unseen)" v={`${best.holdout.beat_nifty_quarters_pct}%`} />
          <Row k="Worst fall 2017–26" v={`${best.full.max_dd_pct}% vs ${best.full.nifty_max_dd_pct}%`} color={C.down} />
        </Card>
      )}
      {old && (
        <Card>
          <Text style={s.h3}>Old app's swing rules, same test</Text>
          <Row k="Average per trade after costs" v={pct(old.avg_net_pct, 2)} color={C.down} />
          <Row k="Yearly return" v={pct(old.cagr_pct)} color={C.down} />
        </Card>
      )}
      {ri && (
        <Card>
          <Text style={s.h3}>Intraday (2023–26)</Text>
          {Object.entries(ri.results).map(([k, v]) => (
            <Row key={k} k={k.replaceAll('_', ' ')} v={pct((v.holdout || v.full || v).avg_net_pct, 3)} color={(v.holdout || v.full || v).avg_net_pct > 0 ? C.up : C.down} />
          ))}
          <Text style={s.note}>Average per trade on unseen 2025–26 after costs. Nothing here is reliably above zero, which is why intraday is paper-only.</Text>
        </Card>
      )}
      <Pressable onPress={() => Linking.openURL('https://github.com/cravengine-bot/stock-engine-india/tree/reports/swing')}>
        <Text style={[s.note, { color: C.accent }]}>Full reports and every simulated trade →</Text>
      </Pressable>
      <Text style={s.note}>Limits: tested on today's Nifty 500 list (stocks that dropped out are missing, which flatters results a little). Backtests do not guarantee future returns. Not investment advice.</Text>
    </>
  );
}

function SettingsTab({ risk, setRisk }) {
  const [txt, setTxt] = useState(String(risk));
  return (
    <>
      <Text style={s.h1}>Settings</Text>
      <Card>
        <Text style={s.h3}>Risk per trade (₹)</Text>
        <Text style={s.note}>Used to size each plan: quantity = risk ÷ (entry − stop).</Text>
        <TextInput style={s.input} keyboardType="numeric" value={txt} onChangeText={setTxt}
          onEndEditing={() => { const n = Math.max(0, Number(txt) || 0); setRisk(n); AsyncStorage.setItem('risk', String(n)); }} />
      </Card>
      <Card>
        <Text style={s.h3}>When plans update</Text>
        <Row k="Swing" v="Weekdays ~7:00 PM" />
        <Row k="Intraday (paper)" v="Weekdays ~9:35 AM" />
      </Card>
    </>
  );
}

function Main() {
  const [tab, setTab] = useState('Swing');
  const [data, setData] = useState({});
  const [err, setErr] = useState(null);
  const [loading, setLoading] = useState(true);
  const [risk, setRisk] = useState(1000);

  const load = useCallback(async () => {
    setLoading(true); setErr(null);
    const out = {};
    await Promise.all(Object.entries(URLS).map(async ([k, u]) => { try { out[k] = await getJSON(u); } catch (e) { if (k === 'swing') setErr(e.message); } }));
    setData(out); setLoading(false);
  }, []);
  useEffect(() => { load(); AsyncStorage.getItem('risk').then((v) => v && setRisk(Number(v))); }, [load]);

  const body = useMemo(() => {
    if (tab === 'Swing') return <SwingTab d={data.swing} risk={risk} />;
    if (tab === 'Intraday') return <IntradayTab d={data.intraday} />;
    if (tab === 'Record') return <RecordTab d={data.swing} i={data.intraday} />;
    if (tab === 'Proof') return <ProofTab r2={data.report2} r1={data.report1} ri={data.intraReport} />;
    return <SettingsTab risk={risk} setRisk={setRisk} />;
  }, [tab, data, risk]);

  return (
    <SafeAreaView style={s.root} edges={['top', 'bottom']}>
      <StatusBar style="light" />
      <View style={s.header}>
        <Text style={s.brand}>Rank<Text style={{ color: C.accent }}>wise</Text></Text>
        <Text style={s.dim}>{data.swing ? `data ${data.swing.data_date}` : ''}</Text>
      </View>
      <ScrollView contentContainerStyle={s.scroll} refreshControl={<RefreshControl refreshing={loading} onRefresh={load} tintColor={C.accent} />}>
        {loading && !data.swing ? <ActivityIndicator color={C.accent} style={{ marginTop: 40 }} /> : null}
        {err && !data.swing ? <Card><Text style={s.sub}>Could not load plans ({err}). Pull down to retry.</Text></Card> : null}
        {body}
        <Text style={[s.note, { marginTop: 24 }]}>{data.swing?.disclaimer || 'For education. Not investment advice.'}</Text>
      </ScrollView>
      <View style={s.tabs}>
        {TABS.map((t) => (
          <Pressable key={t} onPress={() => setTab(t)} style={[s.tab, tab === t && s.tabOn]}>
            <Text style={[s.tabT, tab === t && { color: C.text }]}>{t}</Text>
          </Pressable>
        ))}
      </View>
    </SafeAreaView>
  );
}

export default function App() {
  return <SafeAreaProvider><Main /></SafeAreaProvider>;
}

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: C.bg },
  header: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline', paddingHorizontal: 16, paddingVertical: 10 },
  brand: { color: C.text, fontSize: 22, fontWeight: '800', letterSpacing: 0.3 },
  dim: { color: C.dim, fontSize: 12 },
  scroll: { padding: 16, paddingBottom: 40 },
  h1: { color: C.text, fontSize: 20, fontWeight: '700', marginBottom: 4 },
  h2: { color: C.text, fontSize: 16, fontWeight: '700', marginTop: 18, marginBottom: 8 },
  h3: { color: C.text, fontSize: 15, fontWeight: '700', marginBottom: 6 },
  sub: { color: C.dim, fontSize: 13, lineHeight: 19, marginBottom: 8 },
  note: { color: C.dim, fontSize: 12, lineHeight: 17, marginTop: 6 },
  card: { backgroundColor: C.card, borderRadius: 12, borderWidth: 1, borderColor: C.line, padding: 14, marginBottom: 10 },
  row: { flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 3, gap: 12 },
  k: { color: C.dim, fontSize: 13, flexShrink: 1 },
  v: { color: C.text, fontSize: 13, fontWeight: '600', textAlign: 'right', flexShrink: 1 },
  titleRow: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  sym: { color: C.text, fontSize: 18, fontWeight: '800' },
  badge: { borderWidth: 1, borderRadius: 8, paddingHorizontal: 8, paddingVertical: 2, fontSize: 11, fontWeight: '700', overflow: 'hidden' },
  banner: { borderWidth: 1, borderRadius: 12, padding: 12, marginBottom: 12 },
  bannerT: { fontWeight: '800', letterSpacing: 1 },
  input: { borderWidth: 1, borderColor: C.line, borderRadius: 8, color: C.text, padding: 10, marginTop: 8, fontSize: 16 },
  tabs: { flexDirection: 'row', borderTopWidth: 1, borderColor: C.line, backgroundColor: C.card },
  tab: { flex: 1, paddingVertical: 12, alignItems: 'center' },
  tabOn: { borderTopWidth: 2, borderColor: C.accent },
  tabT: { color: C.dim, fontSize: 12, fontWeight: '600' },
});
