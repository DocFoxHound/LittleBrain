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

function inventory () {
  const inv = {}
  for (const it of bot.inventory.items()) inv[it.name] = (inv[it.name] || 0) + it.count
  return inv
}

async function handle (m) {
  if (m.cmd === 'state') {
    const p = bot.entity.position
    const out = { pos: [p.x, p.y, p.z], yaw: bot.entity.yaw, pitch: bot.entity.pitch, onGround: bot.entity.onGround,
      health: bot.health, food: bot.food, held: bot.heldItem ? bot.heldItem.name : null, inventory: inventory(),
      changes }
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
  if (m.cmd === 'quit') { bot.quit(); setTimeout(() => process.exit(0), 200); return { bye: true } }
  return { error: 'unknown command ' + m.cmd }
}
