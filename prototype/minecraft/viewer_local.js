// Adapted from prismarine-viewer's lib/mineflayer.js (MIT License, PrismarineJS):
// the same first-person view server, but listening on 127.0.0.1 only (the original binds every interface).
const { WorldView } = require('prismarine-viewer/viewer')

module.exports = (bot, { viewDistance = 4, firstPerson = true, port = 3007 } = {}) => {
  const express = require('express')
  const app = express()
  const http = require('http').createServer(app)
  const io = require('socket.io')(http, { path: '/socket.io' })
  require('prismarine-viewer/lib/common').setupRoutes(app, '')
  const sockets = []
  io.on('connection', (socket) => {
    socket.emit('version', bot.version)
    sockets.push(socket)
    const worldView = new WorldView(bot.world, viewDistance, bot.entity.position, socket)
    worldView.init(bot.entity.position)
    function botPosition () {
      const packet = { pos: bot.entity.position, yaw: bot.entity.yaw, addMesh: true }
      if (firstPerson) packet.pitch = bot.entity.pitch
      socket.emit('position', packet)
      worldView.updatePosition(bot.entity.position)
    }
    bot.on('move', botPosition)
    botPosition()
    worldView.listenToBot(bot)
    socket.on('disconnect', () => {
      bot.removeListener('move', botPosition)
      worldView.removeListenersFromBot(bot)
      sockets.splice(sockets.indexOf(socket), 1)
    })
  })
  return new Promise(resolve => http.listen(port, '127.0.0.1', () => resolve({
    close: () => { http.close(); for (const s of sockets) s.disconnect() },
    sendPosition: () => io.emit('position', { pos: bot.entity.position, yaw: bot.entity.yaw, pitch: bot.entity.pitch, addMesh: true })
  })))
}
