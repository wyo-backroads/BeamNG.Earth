// Offline World-page action. Pass a packaged beamng_earth folder to exercise that copy of the UI.
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { pathToFileURL } from "node:url"

const mod = process.argv[2] ? pathToFileURL(process.argv[2] + "/") : new URL("../beamng_earth/", import.meta.url)
const ui = new URL("ui/ui-vue/mods/beamngEarth/", mod)
const id = "showAbandonedRailways"
// Use the real JS store and restart view with only the Vue bindings and engine bridge stubbed.
const catalog = name => JSON.parse(readFileSync(new URL(`locales/${name}.json`, ui), "utf8"))
const src = readFileSync(new URL("earthSettingsStore.js", ui), "utf8")
  .replace('import { ref, computed } from "vue"',
    "const ref = value => ({ value }), computed = fn => ({ get value() { return fn() } })")
  .replace(/^import .* from "\.\/i18n\.js"$/m, () => `
    import { createTranslator } from "./i18nCore.js"
    const { t } = createTranslator(${JSON.stringify(catalog("catalogs"))}, ${JSON.stringify(catalog("en"))})
    const startLocalization = () => {}, watchLocale = () => {}, readyLocalization = () => true`)
  .replaceAll('from "./', 'from "' + ui.href)
const page = await import("data:text/javascript;base64," + Buffer.from(src).toString("base64"))
const world = page.categoryNamed("World")
const item = page.visibleItems(world).find(item => item.id === id)
assert.equal(item.name, "Show abandoned railways")
assert.equal(item.type, "bool")
assert.equal(page.defaultSettings[id], false)
assert.match(page.settingText(item.note), /Restart world server/)
assert.match(item.desc, /French/)
const calls = []
let result = { ok: true }
globalThis.window = { bngApi: { engineLua(script, done) {
  calls.push(script)
  done?.(result)
} } }
page.applyState({ settings: { [id]: true } })
assert.equal(page.config.value[id], true)
for (const value of [false, true, false]) {
  page.onSwitchChange(item, value)
  assert.equal(page.config.value[id], value)
  assert.ok(calls.at(-1).includes(`uiSet("${id}", ${value})`))
  page.applyState({ status: { restart: { pending: [id], restartable: true } } })
  assert.match(page.restart.value.text, /Show abandoned railways/)
  assert.equal(page.restart.value.button, true)
  page.applyState({ status: { restart: { pending: [], restartable: true } } })
  assert.equal(page.restart.value.show, false)
}
result = { error: "write failed", value: false }
page.onSwitchChange(item, true)
assert.equal(page.config.value[id], false)
assert.match(page.saveError.value, /write failed/)
console.log("World setting and restart bridge passed offline")
