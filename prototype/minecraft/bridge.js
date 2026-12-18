// The bot side of the brain-Minecraft bridge (note 127): one Mineflayer bot, driven by JSON lines on stdin, answering
// with JSON lines on stdout. Commands:
//   {"cmd":"grid","r":16,"down":4,"up":12}  -> the blocks around the bot (palette + uint16 indices, x fastest, then z, y)
//   {"cmd":"state"}                         -> position, view, health, food, inventory, block changes since last state
//   {"cmd":"act","controls":{"forward":true},"turn":0.3,"pitch":0,"ms":250}  -> hold controls / turn for ms, then stop
//   {"cmd":"quit"}
const mineflayer = require('mineflayer')
const { Vec3 } = require('vec3')
const readline = require('readline')

const name = process.argv[2] || 'brain0'
const port = Number(process.argv[3] || 25570)
const bot = mineflayer.createBot({ host: '127.0.0.1', port, username: name, version: '26.1', auth: 'offline' })
const send = (o) => process.stdout.write(JSON.stringify(o) + '\n')
let changes = []
let lastFurnace = null

bot.on('blockUpdate', (oldB, newB) => {
  if (newB && (!oldB || oldB.name !== newB.name)) changes.push([newB.position.x, newB.position.y, newB.position.z, newB.name])
})
bot.on('error', e => send({ error: String(e) }))
bot.on('kicked', r => send({ error: 'kicked: ' + r }))

bot.once('spawn', async () => {
  await bot.waitForChunksToLoad()
  send({ ready: true, name })
  const rl = readline.createInterface({ input: process.stdin })
  for await (const line of rl) {
    let m
    try { m = JSON.parse(line) } catch (e) { send({ error: 'bad json' }); continue }
    try { send(await handle(m)) } catch (e) { send({ error: String(e) }) }
  }
})

function animals () {   // animals within 16 blocks (note 144)
  const out = []
  for (const e of Object.values(bot.entities)) {
    if (e === bot.entity || !e.position || !e.name || e.type === 'player' || e.name === 'item') continue
    if (e.position.distanceTo(bot.entity.position) > 16) continue
    out.push({ name: e.name, pos: [e.position.x, e.position.y, e.position.z], h: e.height || 1 })
  }
  return out
}

function inventory () {
  const inv = {}
  for (const it of bot.inventory.items()) inv[it.name] = (inv[it.name] || 0) + it.count
  return inv
}

async function craftOnce (m) { return handle({ ...m, cmd: 'craft_once' }) }

async function handle (m) {
  if (m.cmd === 'state') {
    const p = bot.entity.position
    const out = { pos: [p.x, p.y, p.z], yaw: bot.entity.yaw, pitch: bot.entity.pitch, onGround: bot.entity.onGround,
      health: bot.health, food: bot.food, held: bot.heldItem ? bot.heldItem.name : null, inventory: inventory(),
      time: bot.time ? bot.time.timeOfDay : null, dead: bot.health <= 0,
      changes, entities: animals() }
    changes = []
    return out
  }
  if (m.cmd === 'grid') {
    const r = m.r || 16; const down = m.down || 4; const up = m.up || 12
    const c = bot.entity.position.floored()
    const x0 = c.x - r; const y0 = c.y - down; const z0 = c.z - r
    const nx = 2 * r + 1; const ny = down + up + 1; const nz = 2 * r + 1
    const palette = ['air']; const index = { air: 0 }
    const data = new Uint16Array(nx * ny * nz)
    const v = new Vec3(0, 0, 0)
    let i = 0
    for (let y = 0; y < ny; y++) {
      for (let z = 0; z < nz; z++) {
        for (let x = 0; x < nx; x++, i++) {
          v.set(x0 + x, y0 + y, z0 + z)
          const b = bot.blockAt(v, false)
          const n = b ? b.name : 'air'
          if (!(n in index)) { index[n] = palette.length; palette.push(n) }
          data[i] = index[n]
        }
      }
    }
    changes = []
    return { origin: [x0, y0, z0], dims: [nx, ny, nz], palette, data: Buffer.from(data.buffer).toString('base64') }
  }
  if (m.cmd === 'act') {
    const ms = m.ms || 250
    const ctrl = m.controls || {}
    for (const k of Object.keys(ctrl)) bot.setControlState(k, !!ctrl[k])
    if (m.turn || m.pitch) {
      const pitch = Math.max(-1.5, Math.min(1.5, bot.entity.pitch + (m.pitch || 0)))
      await bot.look(bot.entity.yaw + (m.turn || 0), pitch, true)
    }
    await new Promise(r => setTimeout(r, ms))
    for (const k of Object.keys(ctrl)) bot.setControlState(k, false)
    return { done: true }
  }
  if (m.cmd === 'looking_at') {
    const b = bot.blockAtCursor(m.reach || 4.5)
    return { block: b ? b.name : null, pos: b ? [b.position.x, b.position.y, b.position.z] : null }
  }
  if (m.cmd === 'dig') {   // mine a block (note 133): the one at m.pos (found by the Python side's ray), waits until it breaks
    const b = m.pos ? bot.blockAt(new Vec3(m.pos[0], m.pos[1], m.pos[2])) : bot.blockAtCursor(m.reach || 4.5)
    if (!b || b.name === 'air' || !bot.canDigBlock(b)) return { dug: null }
    if (m.tool) {   // the right tool for the block (note 137)
      const it = bot.inventory.items().find(i => i.name === m.tool)
      if (it) await bot.equip(it, 'hand')
    } else if (bot.heldItem) await bot.unequip('hand')
    const yaw = bot.entity.yaw; const pitch = bot.entity.pitch
    try {
      await bot.dig(b, true)
      // look back where it was facing: digging turns the head to the block, and the bot's facing drifted (note 142)
      await bot.look(yaw, pitch, true)
      return { dug: b.name, pos: [b.position.x, b.position.y, b.position.z] }
    } catch (e) { await bot.look(yaw, pitch, true); return { dug: null, error_: String(e) } }
  }
  if (m.cmd === 'craft') {  // once more after a moment if it failed: the bot's view may not have caught up (note 135)
    const r = await craftOnce(m)
    if (r.crafted) return r
    await new Promise(res => setTimeout(res, Number(process.env.CRAFT_RETRY_MS || 150)))
    return await craftOnce(m)
  }
  if (m.cmd === 'craft_once') {  // craft one of an item, at a crafting table within reach if one is needed (note 133)
    const mcData = require('minecraft-data')(bot.version)
    const item = mcData.itemsByName[m.item]
    if (!item) return { crafted: false, why: 'unknown item' }
    // a table within 4 blocks, by looking at each nearby block (findBlock missed some, e.g. diagonal ones; note 135)
    let table = null
    const c = bot.entity.position.floored()
    for (let dx = -4; dx <= 4 && !table; dx++) for (let dz = -4; dz <= 4 && !table; dz++) for (let dy = -2; dy <= 2 && !table; dy++) {
      const b = bot.blockAt(c.offset(dx, dy, dz))
      if (b && b.name === 'crafting_table' && b.position.offset(0.5, 0.5, 0.5).distanceTo(bot.entity.position) <= 4.5) table = b
    }
    let recipes = bot.recipesFor(item.id, null, 1, null)
    let use = null
    if (!recipes.length && table) { recipes = bot.recipesFor(item.id, null, 1, table); use = table }
    if (!recipes.length) return { crafted: false, why: 'no recipe with what is held' + (table ? '' : ' (no table near)') }
    try {
      const had = bot.inventory.count(item.id)
      await bot.craft(recipes[0], 1, use)
      // let the server confirm before anything else: crafting again at once lost items (note 134); wait until the
      // item has arrived (at most CRAFT_SETTLE_MS), not a fixed time (note 139)
      const until = Date.now() + Number(process.env.CRAFT_SETTLE_MS || 250)
      while (bot.inventory.count(item.id) <= had && Date.now() < until) await new Promise(r => setTimeout(r, 25))
      await new Promise(r => setTimeout(r, 30))
      return { crafted: true }
    } catch (e) { return { crafted: false, why: String(e) } }
  }
  if (m.cmd === 'pillar') {   // jump and place a block under yourself: one block up (note 146)
    const it = bot.inventory.items().find(i => i.name === m.item)
    if (!it) return { up: false, why: 'no block' }
    await bot.equip(it, 'hand')
    const y0 = Math.floor(bot.entity.position.y + 0.01)
    const below = bot.blockAt(bot.entity.position.offset(0, -1, 0).floored())
    if (!below || below.name === 'air') return { up: false, why: 'nothing underfoot' }
    await bot.look(bot.entity.yaw, -Math.PI / 2, true)
    bot.setControlState('jump', true)
    const until = Date.now() + 800
    while (bot.entity.position.y < y0 + 1.05 && Date.now() < until) await new Promise(r => setTimeout(r, 20))
    bot.setControlState('jump', false)
    try { await bot.placeBlock(below, new Vec3(0, 1, 0)) } catch (e) { await bot.look(bot.entity.yaw, 0, true); return { up: false, why: String(e) } }
    await new Promise(r => setTimeout(r, 350))
    await bot.look(bot.entity.yaw, 0, true)
    return { up: Math.floor(bot.entity.position.y + 0.01) > y0 }
  }
  if (m.cmd === 'look_dir') {   // face along a direction on the ground (note 150)
    await bot.look(Math.atan2(-m.dx, -m.dz), 0, true)
    return { looked: true }
  }
  if (m.cmd === 'place_against') {   // a block against a face of another (bridging over a drop; note 148)
    const it = bot.inventory.items().find(i => i.name === m.item)
    if (!it) return { placed: false, why: 'none held' }
    const ref = bot.blockAt(new Vec3(m.ref[0], m.ref[1], m.ref[2]))
    if (!ref || ref.name === 'air') return { placed: false, why: 'nothing to place against' }
    try {
      await bot.equip(it, 'hand')
      bot.setControlState('sneak', true)
      await bot.placeBlock(ref, new Vec3(m.face[0], m.face[1], m.face[2]))
      bot.setControlState('sneak', false)
      await new Promise(r => setTimeout(r, 200))
      return { placed: true }
    } catch (e) { bot.setControlState('sneak', false); return { placed: false, why: String(e) } }
  }
  if (m.cmd === 'equip') {   // hold an item (note 144)
    const it = bot.inventory.items().find(i => i.name === m.item)
    if (it) await bot.equip(it, 'hand')
    return { held: it ? it.name : null }
  }
  if (m.cmd === 'attack') {  // hit the nearest animal within reach ahead (note 137)
    const yaw = bot.entity.yaw
    const fwd = new Vec3(-Math.sin(yaw), 0, -Math.cos(yaw))
    const target = bot.nearestEntity(e => {
      if (e.type !== 'animal' && e.type !== 'passive' && e.type !== 'mob' && e.type !== 'hostile') return false
      const d = e.position.minus(bot.entity.position)
      const flat = Math.hypot(d.x, d.z)
      return flat <= 3.5 && (d.x * fwd.x + d.z * fwd.z) / (flat + 1e-9) >= Math.cos(40 * Math.PI / 180)
    })
    if (!target) return { hit: null }
    await bot.lookAt(target.position.offset(0, target.height * 0.5, 0), true)
    bot.attack(target)
    await new Promise(r => setTimeout(r, 300))
    return { hit: target.name }
  }
  if (m.cmd === 'smelt_start') {   // put one item to smelt and fuel if needed into a furnace within reach (note 138)
    const mcData = require('minecraft-data')(bot.version)
    let fb = null
    const c = bot.entity.position.floored()
    for (let dx = -4; dx <= 4 && !fb; dx++) for (let dz = -4; dz <= 4 && !fb; dz++) for (let dy = -2; dy <= 2 && !fb; dy++) {
      const b = bot.blockAt(c.offset(dx, dy, dz))
      if (b && b.name === 'furnace' && b.position.offset(0.5, 0.5, 0.5).distanceTo(bot.entity.position) <= 4.5) fb = b
    }
    if (!fb) return { started: false, why: 'no furnace near' }
    const input = bot.inventory.items().find(i => (m.inputs || ['raw_iron']).includes(i.name))
    if (!input) return { started: false, why: 'nothing to smelt' }
    const fuel = bot.inventory.items().find(i => (m.fuels || ['coal', 'charcoal', 'oak_planks', 'oak_log']).includes(i.name) && i.name !== input.name)
    try {
      const f = await bot.openFurnace(fb)
      if (!f.fuelItem() && !fuel) { f.close(); return { started: false, why: 'no fuel' } }
      if (!f.fuelItem()) await f.putFuel(fuel.type, null, 1)
      await f.putInput(input.type, null, 1)
      f.close()
      await new Promise(r => setTimeout(r, 400))   // let the inventory settle after the furnace window (note 138)
      lastFurnace = fb.position
      return { started: true, input: input.name }
    } catch (e) { return { started: false, why: String(e) } }
  }
  if (m.cmd === 'smelt_take') {   // take what the furnace made (note 138)
    if (!lastFurnace) return { took: null }
    try {
      const f = await bot.openFurnace(bot.blockAt(lastFurnace))
      const out = f.outputItem()
      let name = null
      if (out) { name = out.name; await f.takeOutput() }
      f.close()
      await new Promise(r => setTimeout(r, 400))
      return { took: name }
    } catch (e) { return { took: null, why: String(e) } }
  }
  if (m.cmd === 'eat') {   // eat something edible that is held in the inventory (note 137)
    const mcData = require('minecraft-data')(bot.version)
    // the most filling food carried (note 144)
    const foods = bot.inventory.items().filter(i => mcData.foodsByName && mcData.foodsByName[i.name])
    foods.sort((a, b) => mcData.foodsByName[b.name].foodPoints - mcData.foodsByName[a.name].foodPoints)
    const food = foods[0]
    if (!food) return { ate: null }
    try { await bot.equip(food, 'hand'); await bot.consume(); return { ate: food.name } } catch (e) { return { ate: null, why: String(e) } }
  }
  if (m.cmd === 'place_table') {  // put a block (a crafting table by default) on the ground in front (notes 133, 137)
    const mcData = require('minecraft-data')(bot.version)
    const it = bot.inventory.items().find(i => i.name === (m.item || 'crafting_table'))
    if (!it) return { placed: false, why: 'none held' }
    const yaw = bot.entity.yaw
    const front = m.pos ? new Vec3(m.pos[0], m.pos[1], m.pos[2]) : bot.entity.position.offset(-Math.sin(yaw) * 1.6, -1, -Math.cos(yaw) * 1.6).floored()
    const ground = bot.blockAt(front)
    const above = bot.blockAt(front.offset(0, 1, 0))
    if (!ground || ground.name === 'air' || !above || above.name !== 'air') return { placed: false, why: 'no room' }
    try { await bot.equip(it, 'hand'); await bot.placeBlock(ground, new Vec3(0, 1, 0))
      const until = Date.now() + 250   // until the item has left the inventory (note 139)
      while (bot.inventory.count(it.type) >= it.count && Date.now() < until) await new Promise(r => setTimeout(r, 25))
      return { placed: true } } catch (e) { return { placed: false, why: String(e) } }
  }
  if (m.cmd === 'quit') { bot.quit(); setTimeout(() => process.exit(0), 200); return { bye: true } }
  return { error: 'unknown command ' + m.cmd }
}
