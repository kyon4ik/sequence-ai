<script>
  import { onMount, tick } from 'svelte';
  import { animateMoves, captureMotion } from './table-motion.js';
  import './table.css';

  const storageKey = 'sequence-match';
  let agents = $state.raw([]);
  let opponent = $state('');
  let seat = $state('random');
  let game = $state.raw(null);
  let session = $state.raw(null);
  let selected = $state(null);
  let busy = $state(false);
  let message = $state('');
  let queuePosition = $state(null);
  let seconds = $state(null);
  let table = $state();
  let handCards = $state.raw([]);
  let animating = $state(false);
  let nextCardId = 0;
  let localDeadline = null;
  let pollTimer;
  let pollRequest;
  let aiDelay = 250;
  let unavailable = false;

  const humanTurn = $derived(!!game && !game.outcome && game.current_player === game.human_seat);
  const canAct = $derived(humanTurn && !busy && !animating && seconds !== 0);
  const selectedFace = $derived(handCards.find(card => card.id === selected)?.face);
  const playable = $derived(new Set(game?.legal_actions.map(action => action.card)));
  const targets = $derived(new Map((game?.legal_actions ?? []).filter(a => a.kind === 'play' && a.card === selectedFace).map(a => [a.target, a])));
  const special = $derived(game?.legal_actions.find(a => a.kind === 'pass' || (a.kind === 'exchange' && a.card === selectedFace)));
  const discard = $derived.by(() => {
    const last = game?.actions.findLast(action => action.card);
    return last ? game.discard_piles[last.player].at(-1) : undefined;
  });
  const rival = $derived(agents.find(a => a.id === game?.opponent)?.name ?? game?.opponent);
  const timedOut = $derived(game?.actions.findLast(action => action.player === game.human_seat)?.timed_out);
  const status = $derived.by(() => {
    if (game?.outcome?.kind === 'server_error') return 'The opponent could not finish its turn';
    if (game?.outcome?.kind === 'win') return game.outcome.winner === game.human_seat ? 'You won' : rival + ' won';
    if (game?.outcome) return 'Draw';
    if (humanTurn) return seconds === 0 ? 'Waiting for the timed move…' : 'Your turn';
    return rival + ' is thinking…';
  });

  const redSuit = card => /[♥♦]$/.test(card);
  const jitter = delay => delay * (0.8 + Math.random() * 0.4);

  async function api(path, { method = 'GET', body, signal } = {}) {
    const headers = {};
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    if (session) headers.Authorization = 'Bearer ' + session.token;
    const response = await fetch('/api/' + path, {
      method, headers, body: JSON.stringify(body),
      signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(7000)]) : AbortSignal.timeout(7000)
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw Object.assign(new Error(detail.message || 'Could not reach the game server.'), {
        status: response.status, code: detail.code
      });
    }
    return response.status === 204 ? null : response.json();
  }

  function store(next) {
    session = next;
    if (next) sessionStorage.setItem(storageKey, JSON.stringify(next));
    else sessionStorage.removeItem(storageKey);
  }

  function clear() {
    store(null);
    game = selected = queuePosition = null;
    handCards = [];
    localDeadline = seconds = null;
  }

  function updateClock() {
    seconds = localDeadline === null ? null : Math.max(0, Math.ceil((localDeadline - performance.now()) / 1000));
  }

  async function adopt(next) {
    const previous = game;
    if (previous && next.revision < previous.revision) return;
    const moves = previous ? next.actions.slice(previous.actions.length) : [];
    const motion = table && moves.length > 0 && moves.length <= 4
      && !document.hidden && !matchMedia('(prefers-reduced-motion: reduce)').matches;
    const before = motion ? captureMotion(table, moves) : null;
    const departures = [];

    if (!previous || next.revision !== previous.revision) {
      const retained = handCards.slice();
      for (const [step, move] of moves.entries()) {
        if (move.player !== next.human_seat || !move.card) continue;
        // The server discards the first matching copy and appends each draw.
        const index = retained.findIndex(card => card.face === move.card);
        if (index !== -1) departures[step] = retained.splice(index, 1)[0].id;
      }
      handCards = next.hand.map((face, index) => retained[index]?.face === face
        ? retained[index]
        : { id: nextCardId++, face });
      selected = null;
    }

    game = next;
    localDeadline = next.turn_remaining_ms == null ? null : performance.now() + next.turn_remaining_ms;
    aiDelay = 250;
    updateClock();
    if (before) {
      animating = true;
      try {
        await tick();
        if (table && game === next) await animateMoves(table, previous, next, moves, before, departures);
      } finally {
        animating = false;
      }
    }
  }

  function seated(created) {
    store({ kind: 'match', id: created.match.id, token: created.token });
    queuePosition = null;
    adopt(created.match);
  }

  function stopPoll() {
    clearTimeout(pollTimer);
    pollRequest?.abort();
    pollRequest = null;
  }

  function schedulePoll(delay) {
    clearTimeout(pollTimer);
    if (busy || pollRequest || !session || session.kind === 'pending' || game?.outcome) return;
    if (delay == null) {
      if (unavailable) delay = jitter(5000);
      else if (session.kind === 'queue') delay = jitter(7500);
      else if (localDeadline !== null && localDeadline > performance.now()) {
        delay = Math.min(jitter(10000), localDeadline - performance.now() + 35);
      } else {
        delay = jitter(aiDelay);
        aiDelay = Math.min(1000, aiDelay * 2);
      }
    }
    pollTimer = setTimeout(poll, delay);
  }

  async function sync(signal, conditional = false) {
    if (session.kind === 'queue') {
      const path = 'queue/' + session.id;
      const status = await api(path, { signal });
      if (signal?.aborted) return;
      queuePosition = status.position;
      if (status.position === 0) {
        const created = await api(path, { method: 'POST', signal });
        if (!signal?.aborted) seated(created);
      }
    } else if (session.kind === 'match') {
      const since = game && conditional ? '?since=' + game.revision : '';
      const next = await api('matches/' + session.id + since, { signal });
      if (next && !signal?.aborted) await adopt(next);
    }
  }

  async function poll() {
    const controller = new AbortController();
    pollRequest = controller;
    try {
      await sync(controller.signal, true);
      if (!controller.signal.aborted) {
        if (unavailable) message = '';
        unavailable = false;
      }
    } catch (err) {
      if (controller.signal.aborted) return;
      if (err.status === 404) {
        const waiting = session.kind === 'queue';
        clear();
        message = waiting ? 'Your place in the queue expired.' : 'This match is no longer available.';
      } else if (err.code !== 'waiting') {
        unavailable = true;
        message = err.message;
      }
    } finally {
      if (pollRequest === controller) {
        pollRequest = null;
        schedulePoll();
      }
    }
  }

  async function run(task) {
    if (busy || animating) return;
    stopPoll();
    busy = true;
    message = '';
    unavailable = false;
    try { await task(); }
    catch (err) { message = err.message; }
    finally {
      busy = false;
      schedulePoll();
    }
  }

  async function open() {
    try {
      const created = await api('matches', { method: 'POST', body: session.request });
      if (created.ticket_id) {
        store({ kind: 'queue', id: created.ticket_id, token: created.token });
        queuePosition = created.position;
        if (created.position === 0) await sync();
      } else {
        seated(created);
      }
    } catch (err) {
      if (err.code === 'queue_full' || (err.status >= 400 && err.status < 500)) clear();
      throw err;
    }
  }

  function load() {
    return run(async () => {
      agents = await api('agents');
      if (!opponent) opponent = agents[0]?.id ?? '';
      if (!session) return;
      if (session.kind === 'pending') await open();
      else {
        try { await sync(); }
        catch (err) {
          if (err.status === 404) clear();
          else throw err;
        }
      }
    });
  }

  onMount(() => {
    try {
      const stored = JSON.parse(sessionStorage.getItem(storageKey) || 'null');
      if (stored) store({ kind: 'match', ...stored });
    } catch {
      clear();
    }
    void load();
    const timer = setInterval(updateClock, 200);
    return () => {
      clearInterval(timer);
      stopPoll();
    };
  });

  function refreshVisible() {
    if (document.visibilityState === 'visible') {
      updateClock();
      schedulePoll(0);
    }
  }

  function start() {
    return run(async () => {
      if (session?.kind !== 'pending') {
        const bytes = crypto.getRandomValues(new Uint8Array(32));
        const token = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
        const humanSeat = seat === 'random' ? Math.floor(Math.random() * 2) : seat;
        store({ kind: 'pending', token, request: { opponent, human_seat: humanSeat } });
      }
      await open();
    });
  }

  function play(action) {
    if (!canAct || !action) return;
    return run(async () => {
      try {
        const previous = game;
        const next = await api('matches/' + session.id + '/actions', {
          method: 'POST', body: { revision: previous.revision, action }
        });
        await adopt(next);
      } catch (err) {
        if (err.status === 404) {
          clear();
          throw err;
        }
        await sync();
        if (err.status !== 409) throw err;
      } finally {
        selected = null;
      }
    });
  }

  function leaveQueue() {
    return run(async () => {
      const id = session.id;
      try {
        await api('queue/' + id, { method: 'DELETE' });
      } catch (err) {
        if (err.status !== 404) throw err;
        // A claim may have reached the server before the browser canceled its poll.
        await api('matches/' + id, { method: 'DELETE' }).catch(error => {
          if (error.status !== 404) throw error;
        });
      }
      clear();
    });
  }

  function leave() {
    if (game.outcome || confirm('Abandon this match and return to the table setup?')) {
      return run(async () => {
        try { await api('matches/' + session.id, { method: 'DELETE' }); }
        catch (err) { if (err.status !== 404) throw err; }
        clear();
      });
    }
  }
</script>

<svelte:document onvisibilitychange={refreshVisible} />

<svelte:head><title>Sequence · Game table</title></svelte:head>
<header class={{ 'match-header': game }}>
  <div class="brand"><span aria-hidden="true">▧</span> Sequence</div>
  {#if game}
    <button class="leave-match" onclick={leave} disabled={busy || animating}>{game.outcome ? 'New match' : 'Abandon'}</button>
  {/if}
</header>
<main class={{ match: game }}>
  {#if message}<p role="alert">{message} <button disabled={busy || animating} onclick={load}>Reconnect</button></p>{/if}
  {#if session?.kind === 'queue'}
    <section class="lobby">
      <div class="setup">
        <h1>Waiting for a seat</h1>
        <p aria-live="polite">{queuePosition > 0 ? 'Position in queue: ' + queuePosition : 'Checking for your seat…'}</p>
        <button disabled={busy} onclick={leaveQueue}>Leave queue</button>
      </div>
    </section>
  {:else if !game}
    <section class="lobby">
      <div class="poster" aria-hidden="true"><div class="fan"><i>Q♣</i><i class="red">K♥</i><i>A<small>♠</small><b>♠</b></i></div><span>♣　<span class="red">♦　♥</span>　♠</span></div>
      <div class="setup"><h1>Take a seat.</h1><p>Play Sequence against an AI opponent. Connect five chips in a row to claim a sequence.</p>
        <label>Opponent<select bind:value={opponent} disabled={busy}>{#each agents as agent (agent.id)}<option value={agent.id}>{agent.name}</option>{/each}</select></label>
        <label>Turn order
          <select bind:value={seat} disabled={busy}>
            <option value="random">Random</option>
            <option value={0}>Play first</option>
            <option value={1}>Play second</option>
          </select>
        </label>
        <button class="primary" disabled={busy || !opponent || session?.kind === 'match'} onclick={start}>Deal the cards <span>→</span></button>
      </div>
    </section>
  {:else}
    <div class={['layout', { animating }]} bind:this={table}>
      <section class="tabletop" aria-label="Match status">
        <div class="turn-info">
          <div class="players mono">
            <span><i class={['marker', { blue: game.human_seat === 1 }]}></i> You</span>
            <span class="opponent"><i class={['marker', { blue: game.human_seat === 0 }]}></i> {rival}</span>
          </div>
          <h2 class="turn-status" aria-live="polite">{status}</h2>
          {#if timedOut}<div class="timeout" role="status">Time ran out. A random move was played.</div>{/if}
        </div>
        {#if humanTurn && seconds !== null}
          <div class={['turn-clock', { urgent: seconds <= 5 }]}>
            <span role="timer" aria-label="Time remaining">{seconds}<span class="clock-unit">s</span></span>
          </div>
        {/if}
      </section>

      <div class="board-slot">
        <section class="board" aria-label="Game board">
          {#each game.board as card, index (index)}
            {@const owner = game.chips[index]}
            {@const claimed = game.sequences.map(lines => lines.some(line => line.includes(index)))}
            {@const last = game.actions.at(-1)?.target === index}
            <button class={{ corner: !card, valid: targets.has(index), red: redSuit(card), seqRed: claimed[0], seqBlue: claimed[1], last }} disabled={!canAct || !targets.has(index)} onclick={() => play(targets.get(index))}
              aria-label={'Row ' + (Math.floor(index/10)+1) + ', column ' + (index%10+1) + ', ' + (card ?? 'free corner') + (owner === null ? '' : owner === game.human_seat ? ', your chip' : ', opponent chip') + (claimed.some(Boolean) ? ', sequence' : '') + (last ? ', last move' : '')}>
              <span class={{ revealed: owner !== null && targets.has(index) }}>{card ?? '✧'}</span>{#if owner !== null}<span class={['chip', { blue: owner === 1 }]}>{owner === 0 ? '●' : '◆'}</span>{/if}
            </button>
          {/each}
        </section>
      </div>

      <section class="hand-panel" aria-labelledby="hand-title">
        <div class="hand-header">
          <h3 id="hand-title">Your hand</h3>
          {#if special}
            <button class="hand-action" disabled={!canAct} onclick={() => play(special)}>{special.kind === 'pass' ? 'Pass turn' : 'Exchange ' + special.card}</button>
          {/if}
        </div>
        <div class="hand">
          {#each handCards as { id, face } (id)}
            <button data-card-id={id} class={{ unplayable: humanTurn && !playable.has(face), red: redSuit(face), chosen: selected === id }}
              disabled={!canAct || !playable.has(face)} aria-pressed={selected === id} onclick={() => selected = selected === id ? null : id}>
              {face.slice(0, -1)}<strong>{face.slice(-1)}</strong>
            </button>
          {/each}
        </div>
      </section>

      <div class="piles">
        <figure>
          <div class={['deck', { empty: !game.draw_pile_size }]} aria-hidden="true">▧</div>
          <figcaption>Draw · {game.draw_pile_size}</figcaption>
        </figure>
        <figure>
          <div class={['discard', { empty: !discard, red: redSuit(discard) }]}>{discard ?? '—'}</div>
          <figcaption>Discard</figcaption>
        </figure>
      </div>
      <div class="table-motion" aria-hidden="true" inert></div>
    </div>
  {/if}
</main>
