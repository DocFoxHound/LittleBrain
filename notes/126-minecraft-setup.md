# 126: Phase 7 begins: a local Minecraft server and a bot that moves

*2026-12-08. Owner: start Minecraft training and testing. Choices: Minecraft Java 26.1 (the bot client, Mineflayer
4.39.0, is tested up to 26.1; its data for 26.2/26.3 is missing), EULA accepted by the owner, a flat peaceful world
with simple goals (walk to a target, then wood → planks → sticks → pickaxe), a small action set.*

## Done
- **Training server** in `~/minecraft-training-server` (outside the repo): Mojang's official 26.1 server (checksum
  verified against Mojang's manifest), Java 25, `server-ip=127.0.0.1`, port 25570 (the owner's 26.3 server keeps
  25565), offline accounts for the bots, flat world (bedrock, 2 dirt, grass; plains), no structures, peaceful.
- `prototype/minecraft/server.py`: starts the server as a child process, sends console commands (lockstep time with
  `/tick freeze` / `/tick step` will go this way), stops it.
- `prototype/minecraft/bot_test.js`: a Mineflayer bot joins, stands on grass with health 20 and food 20, and walks
  8.4 m in 2 s. `package.json` pins Mineflayer; `node_modules/` is not committed.

## The first-person view: the browser route failed
prismarine-viewer's headless mode needs the native `gl` package (no prebuilt binary for Node 22; compiling failed).
Its normal mode serves the view as a web page; `viewer_local.js` (adapted from it, MIT) listens on 127.0.0.1 only,
since the original binds every interface. Headless Chromium (the installed Playwright builds, via `puppeteer-core`)
loads the page, but it never draws a frame (no animation frames in 15 s, even after 45 s), so screenshots and canvas
grabs hang. The viewer (three.js 0.128) appears not to cope with 26.1 here; not debugged further.
