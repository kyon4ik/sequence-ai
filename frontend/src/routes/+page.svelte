<script>
  import { onMount, tick } from 'svelte';
  import './table.css';

  let agents = $state.raw([]);
  let opponent = $state('');
  let seat = $state(0);
  let game = $state.raw(null);
  let session = $state.raw(null);
  let selected = $state(null);
  let busy = $state(true);
  let message = $state('');
  let targets = $derived(new Map((game?.legal_actions ?? []).filter(a => a.kind === 'play' && a.card === selected).map(a => [a.target, a])));
  let special = $derived(game?.legal_actions.filter(a => a.kind === 'pass' || (a.kind === 'exchange' && a.card === selected)) ?? []);
  let rival = $derived(agents.find(a => a.id === game?.opponent)?.name ?? game?.opponent);
  let status = $derived(!game?.outcome ? 'Your turn' : game.outcome.kind === 'win' ? (game.outcome.winner === game.human_seat ? 'You won' : rival + ' won') : 'Draw');

  let deck = $state();
  let hand = $state();
  let thinking = $state(false);
  const redSuit = card => /[♥♦]$/.test(card);
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));

  async function animateDraw() {
    await tick();
    const card = hand?.lastElementChild;
    if (!card || !deck || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const from = deck.getBoundingClientRect();
    const to = card.getBoundingClientRect();
    card.animate([
      { transform: `translate(${from.left - to.left}px, ${from.top - to.top}px) scale(.7) rotate(-8deg)`, opacity: .4 },
      { transform: 'none', opacity: 1 }
    ], { duration: 380, easing: 'ease-out' });
  }

  // The server commits both seats together. Reveal each recorded reply in turn.
  async function reveal(next, previous) {
    const offset = previous?.actions.length ?? 0;
    let chips = previous?.chips.slice() ?? Array(next.board.length).fill(null);
    const sequences = previous?.sequences.slice() ?? [[], []];
    let discards = previous?.discard_piles ?? [[], []];
    // On an opening AI turn, every discarded card came from the initial draw pile.
    let remaining = previous?.draw_pile_size ?? next.draw_pile_size + next.discard_piles.flat().length;
    game = { ...next, chips, sequences, discard_piles: discards, draw_pile_size: remaining, actions: next.actions.slice(0, offset), outcome: null };
    for (const [index, move] of next.actions.slice(offset).entries()) {
      thinking = move.player !== next.human_seat;
      if (thinking) await pause(650);
      if (move.kind === 'play') {
        chips = chips.slice();
        chips[move.target] = chips[move.target] === null ? move.player : null;
        sequences[move.player] = next.sequences[move.player];
      }
      if (move.card) {
        discards = discards.map((pile, seat) => seat === move.player ? [...pile, move.card] : pile);
        if (offset + index + 1 === next.actions.length) {
          discards = next.discard_piles;
          remaining = next.draw_pile_size;
        } else {
          remaining--;
          if (remaining === 0) {
            remaining = discards.flat().length;
            discards = [[], []];
          }
        }
      }
      game = { ...game, chips, discard_piles: discards, draw_pile_size: remaining, sequences: sequences.slice(), actions: next.actions.slice(0, offset + index + 1) };
      if (!thinking && move.card && next.hand.length === previous?.hand.length) await animateDraw();
    }
    thinking = false;
    game = next;
  }

  async function api(path, method = 'GET', body) {
    const headers = { 'Content-Type': 'application/json' };
    if (session) headers.Authorization = 'Bearer ' + session.token;
    const res = await fetch('/api/' + path, { method, headers, body: JSON.stringify(body) });
    if (!res.ok) {
      const detail = await res.json();
      throw Object.assign(new Error(detail.message), { status: res.status });
    }
    if (res.status !== 204) return res.json();
  }

  function clear() {
    sessionStorage.removeItem('sequence-match');
    session = game = selected = null;
  }

  async function run(task) {
    busy = true;
    message = '';
    try { await task(); }
    catch (err) { message = err.message; }
    finally { busy = false; }
  }

  async function restore() {
    try { game = await api('matches/' + session.id); }
    catch (err) { if (err.status === 404) clear(); else throw err; }
  }

  function load() {
    return run(async () => {
      agents = await api('agents');
      opponent = agents[0]?.id ?? '';
      session = JSON.parse(sessionStorage.getItem('sequence-match') || 'null');
      if (session) await restore();
    });
  }
  onMount(() => { load(); });

  function start() {
    return run(async () => {
      const created = await api('matches', 'POST', { opponent, human_seat: seat });
      await reveal(created.match, null);
      session = { id: game.id, token: created.token };
      sessionStorage.setItem('sequence-match', JSON.stringify(session));
    });
  }

  function play(action) {
    return run(async () => {
      try {
        const next = await api('matches/' + session.id + '/actions', 'POST', { revision: game.revision, action });
        selected = null;
        await reveal(next, game);
      }
      catch (err) { await restore(); throw err; }
      finally { selected = null; }
    });
  }

  function leave() {
    if (game.outcome || confirm('End this match and return to the table setup?')) {
      run(async () => {
        try { await api('matches/' + session.id, 'DELETE'); }
        catch (err) { if (err.status !== 404) throw err; }
        clear();
      });
    }
  }
</script>

<svelte:head><title>Sequence · Game table</title></svelte:head>
<header><div class="brand"><span aria-hidden="true">▧</span> Sequence</div><span class="mono">GAME TABLE</span></header>
<main>
  {#if message}<p role="alert">{message} <button disabled={busy} onclick={load}>Reconnect</button></p>{/if}
  {#if !game}
    <section class="lobby">
      <div class="poster" aria-hidden="true"><div class="fan"><i>Q♣</i><i class="red">K♥</i><i>A<small>♠</small><b>♠</b></i></div><span>♣　<span class="red">♦　♥</span>　♠</span></div>
      <div class="setup"><h1>Take a seat.</h1><p>Play Sequence against an AI opponent. Connect five chips in a row to claim a sequence.</p>
        <label>Opponent<select bind:value={opponent} disabled={busy}>{#each agents as agent (agent.id)}<option value={agent.id}>{agent.name}</option>{/each}</select></label>
        <label>Turn order<select bind:value={seat} disabled={busy}><option value={0}>Play first</option><option value={1}>Play second</option></select></label>
        <button class="primary" disabled={busy || !opponent || !!session} onclick={start}>Deal the cards <span>→</span></button>
      </div>
    </section>
  {:else}
    <section class="gamehead"><div><div class="mono">YOU VS {rival}</div><h1>Game table</h1></div><button onclick={leave} disabled={busy}>{game.outcome ? 'New match' : 'End match'}</button></section>
    <div class="layout"><section class="board" aria-label="Game board">
      {#each game.board as card, index (index)}
        {@const owner = game.chips[index]}
        {@const claimed = game.sequences.map(lines => lines.some(line => line.includes(index)))}
        {@const last = game.actions.at(-1)?.target === index}
        <button class:corner={!card} class:valid={targets.has(index)} class:red={redSuit(card)} class:seqRed={claimed[0]} class:seqBlue={claimed[1]} class:last disabled={busy || !targets.has(index)} onclick={() => play(targets.get(index))}
          aria-label={'Row ' + (Math.floor(index/10)+1) + ', column ' + (index%10+1) + ', ' + (card ?? 'free corner') + (owner === null ? '' : owner === game.human_seat ? ', your chip' : ', opponent chip') + (claimed.some(Boolean) ? ', sequence' : '') + (last ? ', last move' : '')}>
          <span class:revealed={owner !== null && targets.has(index)}>{card ?? '✧'}</span>{#if owner !== null}<span class="chip" class:blue={owner === 1}>{owner === 0 ? '●' : '◆'}</span>{/if}
        </button>
      {/each}
    </section>
    <aside>
      <div class="tabletop">
        <div><div class="mono"><span class="marker" class:blue={game.human_seat === 1}></span> YOU · {game.human_seat === 0 ? 'RED' : 'BLUE'}</div>
          <h2 aria-live="polite">{thinking ? rival + '’s turn' : busy ? 'Playing…' : status}</h2>
        </div>
      </div>
      <div class="piles">
        <figure>
          <div bind:this={deck} class="deck" class:empty={!game.draw_pile_size} class:last={game.actions.at(-1)?.kind === 'exchange'} aria-hidden="true">▧</div>
          <figcaption>Draw · {game.draw_pile_size}</figcaption>
        </figure>
        {#each game.discard_piles as pile, seat (seat)}
          {@const top = pile.at(-1)}
          <figure>
            <div class="discard" class:empty={!top} class:red={redSuit(top)}>{top ?? '—'}</div>
            <figcaption>{seat === game.human_seat ? 'Your discard' : 'AI discard'}</figcaption>
          </figure>
        {/each}
      </div>
      <h3>Your hand</h3>
      <div class="hand" bind:this={hand}>{#each game.hand as card, i (i)}
        <button class:unplayable={!game.legal_actions.some(a => a.card === card)} class:red={redSuit(card)} class:chosen={selected === card} disabled={busy || !game.legal_actions.some(a => a.card === card)} aria-pressed={selected === card} onclick={() => selected = selected === card ? null : card}>{card.slice(0,-1)}<strong>{card.slice(-1)}</strong></button>
      {/each}</div>
      {#each special as action (action.kind)}<button class="primary" disabled={busy} onclick={() => play(action)}>{action.kind === 'pass' ? 'Pass turn' : 'Exchange ' + action.card}</button>{/each}
    </aside></div>
  {/if}
</main>
