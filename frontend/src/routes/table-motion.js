const easeOut = 'cubic-bezier(.22, 1, .36, 1)';
const easeInOut = 'cubic-bezier(.65, 0, .35, 1)';
const stagger = 280;
const discardTime = 230;
const drawTime = 270;

export function captureMotion(table, moves) {
  const hand = new Map(Array.from(table.querySelectorAll('[data-card-id]'), card =>
    [Number(card.dataset.cardId), card.getBoundingClientRect()]));
  const cells = table.querySelectorAll('.board button');
  const chips = new Map();
  for (const move of moves) {
    if (move.kind !== 'play') continue;
    const chip = cells[move.target].querySelector('.chip');
    if (chip) chips.set(move.target, chip.getBoundingClientRect());
  }
  return { hand, chips };
}

function centerCard(anchor, size) {
  return {
    left: anchor.left + (anchor.width - size.width) / 2,
    top: anchor.top + (anchor.height - size.height) / 2,
    width: size.width,
    height: size.height
  };
}

export async function animateMoves(table, previous, next, moves, before, departures) {
  const layer = table.querySelector('.table-motion');
  const deck = table.querySelector('.deck').getBoundingClientRect();
  const opponent = centerCard(table.querySelector('.opponent').getBoundingClientRect(), deck);
  const discard = table.querySelector('.discard').getBoundingClientRect();
  const cells = table.querySelectorAll('.board button');
  const cards = Array.from(table.querySelectorAll('[data-card-id]'), card => ({
    card, id: Number(card.dataset.cardId), rect: card.getBoundingClientRect()
  }));
  const layerRect = layer.getBoundingClientRect();
  const effects = [];

  function animate(element, frames, timing) {
    const animation = element.animate(frames, timing);
    effects.push(animation.finished.catch(() => {}));
    return animation;
  }

  function float(element, rect) {
    Object.assign(element.style, {
      left: (rect.left - layerRect.left) + 'px',
      top: (rect.top - layerRect.top) + 'px',
      width: rect.width + 'px',
      height: rect.height + 'px'
    });
    layer.append(element);
  }

  function travel(face, from, to, delay, duration) {
    const card = document.createElement('span');
    card.className = 'motion-card';
    if (face) {
      card.classList.toggle('red', /[♦♥]$/.test(face));
      const suit = document.createElement('strong');
      suit.textContent = face.slice(-1);
      card.append(face.slice(0, -1), suit);
    } else {
      card.classList.add('face-down');
      card.textContent = '▧';
    }
    float(card, to);
    animate(card, [
      { opacity: 0, transform: `translate(${from.left - to.left}px, ${from.top - to.top}px) scale(${from.width / to.width}, ${from.height / to.height}) rotate(-7deg)` },
      { opacity: 1, offset: .18 },
      { opacity: 1, transform: 'none' }
    ], { delay, duration, easing: easeOut }).finished.then(() => card.remove(), () => card.remove());
    card.style.transformOrigin = 'top left';
    card.style.opacity = '0';
  }

  let lastHumanDraw = 0;
  const chipChanges = new Map();
  for (const [index, move] of moves.entries()) {
    const delay = index * stagger;
    if (move.kind === 'play') {
      const changes = chipChanges.get(move.target) ?? [];
      changes.push({ player: move.player, delay: delay + 75 });
      chipChanges.set(move.target, changes);
    }

    if (move.kind === 'pass') {
      animate(table.querySelector('.turn-status'), [
        { opacity: 1 }, { opacity: .55 }, { opacity: 1 }
      ], { delay, duration: 310, easing: easeInOut });
      continue;
    }

    const human = move.player === next.human_seat;
    const source = human ? before.hand.get(departures[index]) ?? deck : opponent;
    travel(move.card, source, discard, delay, discardTime);

    if (human) {
      lastHumanDraw = delay + 135;
    } else if (index < moves.length - 1 || next.hand_sizes[move.player] >= previous.hand_sizes[move.player]) {
      travel(null, deck, opponent, delay + 135, drawTime);
    }
  }

  for (const [index, { card, id, rect }] of cards.entries()) {
    const from = before.hand.get(id);
    if (from) {
      if (from.x !== rect.x || from.y !== rect.y) {
        animate(card, [
          { transform: `translate(${from.x - rect.x}px, ${from.y - rect.y}px)` },
          { transform: 'none' }
        ], { duration: 290, easing: easeOut });
      }
    } else if (lastHumanDraw) {
      // Keep the real card hidden and disabled until the decorative card lands.
      travel(next.hand[index], deck, rect, lastHumanDraw, drawTime);
      animate(card, [{ opacity: 0 }, { opacity: 1 }], {
        duration: lastHumanDraw + drawTime, easing: 'steps(1, end)'
      });
    }
  }

  for (const [index, changes] of chipChanges) {
    const cell = cells[index];
    const placed = cell.querySelector('.chip');
    const rect = cell.getBoundingClientRect();
    const place = { opacity: 0, transform: 'translateY(-30%) scale(1.24)' };
    const settled = { opacity: 1, transform: 'none' };
    const remove = { opacity: 0, transform: 'translateY(-35%) scale(.7)' };

    let owner = previous.chips[index];
    let placement = null;
    for (const change of changes) {
      if (owner === null) {
        owner = change.player;
        placement = change.delay;
        continue;
      }

      const ghost = document.createElement('span');
      ghost.className = owner === 1 ? 'chip blue' : 'chip';
      ghost.textContent = owner === 1 ? '◆' : '●';
      ghost.style.fontSize = getComputedStyle(cell).fontSize;
      const defaultRect = {
        left: rect.left + rect.width * .1, top: rect.top + rect.height * .1,
        width: rect.width * .8, height: rect.height * .8
      };
      float(ghost, placement === null ? before.chips.get(index) ?? defaultRect : defaultRect);
      let animation;
      if (placement === null) {
        animation = animate(ghost, [settled, remove], { delay: change.delay, duration: 220, easing: easeInOut, fill: 'backwards' });
      } else {
        const hold = change.delay - placement;
        const duration = hold + 220;
        animation = animate(ghost, [
          { ...place, easing: easeOut },
          { ...settled, offset: 210 / duration },
          { ...settled, offset: hold / duration, easing: easeInOut },
          remove
        ], { delay: placement, duration, fill: 'backwards' });
      }
      animation.finished.then(() => ghost.remove(), () => ghost.remove());
      owner = placement = null;
    }

    if (placed && placement !== null) {
      animate(placed, [place, settled], { delay: placement, duration: 260, easing: easeOut, fill: 'backwards' });
    }
  }

  await Promise.all(effects);
}
