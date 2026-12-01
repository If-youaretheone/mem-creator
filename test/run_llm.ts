// 多轮对话示例 - 测试缓存命中
import { LLMClient } from './LLMClient.ts'
import { TokenTracker } from './TokenTracker.ts'
import { writeFileSync, readFileSync } from 'fs'

const SYSTEM_PROMPT = `你是一个专业的AI编程助手。请直接回答用户问题,不要重复问题。`
const TEST_MODE = false  // 设为true只为测试HTML生成

async function main() {
  if (TEST_MODE) {
    generateTestHtml()
    return
  }
  const fs = await import('fs')
  const tomlContent = fs.readFileSync('./config.toml', 'utf-8')
  
  const config: any = {}
  for (const line of tomlContent.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed || trimmed.startsWith('#')) continue
    if (trimmed.startsWith('[')) continue
    if (trimmed.includes('=')) {
      const [key, value] = trimmed.split('=').map(s => s.trim())
      const v = value.replace(/^["']|["']$/g, '')
      config[key] = v
    }
  }
  
  const client = new LLMClient({
    api_key: config.OPENAI_API_KEY,
    base_url: config.base_url || 'https://api.deepseek.com',
    model: 'deepseek-v4-flash',
    temperature: 0.7,
    max_tokens: 800
  })
  
  const tracker = new TokenTracker()
  
  // 多轮对话历史
  const history: Array<{ role: string; content: string }> = []
  
  console.log('=== 第1轮 ===')
  const r1 = await client.chat([
    { role: 'system', content: SYSTEM_PROMPT },
    { role: 'user', content: '用Python写一个简单的计算器，能计算加减乘除' }
  ])
  console.log('用户: 用Python写一个简单的计算器')
  console.log('回复(前100字):', r1.content.slice(0, 100) + '...')
  console.log('Token:', r1.usage)
  history.push({ role: 'user', content: '用Python写一个简单的计算器，能计算加减乘除' })
  history.push({ role: 'assistant', content: r1.content })
  tracker.recordFromLLM('chat', '第1轮', r1)
  
  console.log('\n=== 第2轮 ===')
  const r2 = await client.chat([
    { role: 'system', content: SYSTEM_PROMPT },
    ...history  // 传递完整历史以命中缓存
  ])
  console.log('用户: 加个乘方功能')
  console.log('回复(前100字):', r2.content.slice(0, 100) + '...')
  console.log('Token:', r2.usage)
  history.push({ role: 'user', content: '加个乘方功能' })
  history.push({ role: 'assistant', content: r2.content })
  tracker.recordFromLLM('chat', '第2轮', r2)
  
console.log('\n=== 第3轮 ===')
  const r3 = await client.chat([
    { role: 'system', content: SYSTEM_PROMPT },
    ...history
  ])
  console.log('用户: 支持键盘输入')
  console.log('回复(前100字):', r3.content.slice(0, 100) + '...')
  console.log('Token:', r3.usage)
  history.push({ role: 'user', content: '支持键盘输入' })
  history.push({ role: 'assistant', content: r3.content })
  tracker.recordFromLLM('chat', '第3轮', r3)
  
  console.log('\n=== 第4轮 ===')
  const r4 = await client.chat([
    { role: 'system', content: SYSTEM_PROMPT },
    ...history
  ])
  console.log('用户: 改成图形界面')
  console.log('Reply:', r4.content.slice(0, 50))
  console.log('Token:', r4.usage)
  history.push({ role: 'user', content: '换一个深色主题' })
  history.push({ role: 'assistant', content: r4.content })
  tracker.recordFromLLM('chat', '第4轮', r4)
  
  tracker.log()
  tracker.saveToFile('../logs')  // 保存到日志文件
  
  // 从API响应中获取真实token数据
  const roundStats = [
    { round: 1, tokens: r1.usage?.tokens || 0, cached: r1.usage?.cached_tokens || 0 },
    { round: 2, tokens: r2.usage?.tokens || 0, cached: r2.usage?.cached_tokens || 0 },
    { round: 3, tokens: r3.usage?.tokens || 0, cached: r3.usage?.cached_tokens || 0 },
    { round: 4, tokens: r4.usage?.tokens || 0, cached: r4.usage?.cached_tokens || 0 }
  ]
  
  const totalTokens = roundStats.reduce((s, r) => s + r.tokens, 0)
  const totalCached = roundStats.reduce((s, r) => s + r.cached, 0)
  const savedPercent = Math.round(totalCached / totalTokens * 100)
  
  console.log('\n=== Token统计 ===')
  console.log('总计:', totalTokens, '缓存命中:', totalCached, '(节省' + savedPercent + '%)')
  roundStats.forEach(r => console.log(`第${r.round}轮: ${r.tokens} tokens, 缓存: ${r.cached}`))
  
  // 保存会话（追加新会话）
  let existingSessions: any[] = []
  try {
    const existing = JSON.parse(readFileSync('../对话数据.json', 'utf-8'))
    existingSessions = existing.sessions || []
  } catch {}
  
  const newSession = {
    id: 'session_' + Date.now(),
    time: new Date().toLocaleString('zh-CN'),
    title: 'Python计算器',
    preview: '计算器:加减乘除→乘方→键盘输入→图形界面',
    total: totalTokens,
    cached: totalCached,
    savedPercent: savedPercent,
    history: history
  }
  
  // 追加新会话
  const allSessions = [newSession, ...existingSessions]
  const data = {
    sessions: allSessions,
    currentSession: newSession.id
  }
  
  writeFileSync('../对话数据.json', JSON.stringify(data, null, 2))
  console.log('已保存对话到 对话数据.json')
  
  generateHtml(data)
}

function generateHtml(data: any) {
  const currentSession = data.sessions[0]
  
  // 直接从会话读取真实Token统计
  const totalTokens = currentSession.total || 0
  const totalCached = currentSession.cached || 0
  const savedPercent = currentSession.savedPercent || 0
  
  // Token明细
  const statsHtml = `<span>总消耗: ${totalTokens} | 缓存: ${totalCached} | 节省: ${savedPercent}%</span>
  <span>${currentSession.history.filter(h => h.role === 'user').length}轮对话</span>`
  
  // 会话列表（TEST_MODE时支持点击切换）
  const sessionsHtml = data.sessions.map((s: any) => {
    const clickAttr = TEST_MODE ? `onclick="showSession('${s.id}')"` : ''
    return `<div class="session-item ${s.id === data.currentSession ? 'active' : ''}" ${clickAttr}>
      <div class="session-title">${s.title}</div>
      <div class="session-time">${s.time}</div>
      <div class="session-preview">${s.preview}</div>
    </div>`
  }).join('')
  
  function renderHistory(history: any[]) {
    return history.map((h: any) => {
      const isUser = h.role === 'user'
      const avatar = isUser ? '👤' : '🤖'
      let content = h.content
        .replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\n/g, '<br>')
      return `<div class="msg ${h.role}">
        <div class="avatar">${avatar}</div>
        <div class="content">${content}</div>
      </div>`
    }).join('')
  }
  
  const messagesHtml = renderHistory(currentSession.history)
  
  const html = `<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>对话记录</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f0f0f0; height: 100vh; display: flex; }
    .sidebar { width: 260px; background: white; border-right: 1px solid #e5e5e5; display: flex; flex-direction: column; }
    .sidebar-header { padding: 16px; border-bottom: 1px solid #e5e5e5; }
    .sidebar-header h2 { font-size: 14px; color: #333; }
    .session-list { flex: 1; overflow-y: auto; }
    .session-item { padding: 14px 16px; border-bottom: 1px solid #f5f5f5; cursor: pointer; }
    .session-item:hover { background: #f9f9f9; }
    .session-item.active { background: #f0f0f0; }
    .session-title { font-size: 14px; color: #333; margin-bottom: 4px; }
    .session-time { font-size: 11px; color: #999; }
    .session-preview { font-size: 12px; color: #666; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .main { flex: 1; display: flex; flex-direction: column; }
    .chat-header { padding: 16px 24px; background: white; border-bottom: 1px solid #e5e5e5; display: flex; justify-content: space-between; align-items: center; }
    .chat-title { font-size: 16px; font-weight: 600; color: #333; }
    .chat-info { font-size: 12px; color: #999; }
    .stats-mini { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; font-size: 12px; }
    .stats-mini .total { font-weight: 600; color: #333; }
    .stat-item { color: #666; background: #f0f0f0; padding: 3px 8px; border-radius: 6px; font-size: 11px; }
    .stat-item .cached { color: #22c55e; }
    .chat-body { flex: 1; padding: 20px; overflow-y: auto; background: #f0f0f0; }
    .chat-content { max-width: 900px; margin: 0 auto; }
    .msg { display: flex; gap: 12px; margin-bottom: 20px; align-items: flex-start; }
    .msg.user { flex-direction: row-reverse; }
    .avatar { width: 32px; height: 32px; border-radius: 50%; background: #333; color: white; display: flex; align-items: center; justify-content: center; font-size: 16px; flex-shrink: 0; }
    .msg.user .avatar { margin-left: 12px; }
    .content { font-size: 14px; line-height: 1.6; padding: 12px 16px; border-radius: 16px; max-width: 70%; }
    .msg.assistant .content { background: white; color: #333; border-bottom-left-radius: 4px; box-shadow: 0 1px 2px rgba(0,0,0,0.05); }
    .msg.user .content { background: #333; color: white; border-bottom-right-radius: 4px; }
    .content code { background: rgba(0,0,0,0.1); padding: 2px 6px; border-radius: 4px; font-size: 12px; }
  </style>
</head>
<body>
  <script>window.__sessionData__ = ${JSON.stringify(data)};</script>
  <div class="sidebar">
    <div class="sidebar-header">
      <h2>对话记录</h2>
    </div>
    <div class="session-list">${sessionsHtml}</div>
  </div>
  
  <div class="main">
    <div class="chat-header">
      <div>
        <div class="chat-title" id="chatTitle">${currentSession.title}</div>
        <div class="chat-info" id="chatInfo">${currentSession.id} · ${currentSession.time}</div>
      </div>
      <div class="stats-mini">
        ${statsHtml}
      </div>
    </div>
<div class="chat-body">
      <div class="chat-content">${messagesHtml}</div>
    </div>
  </div>
  
  ${TEST_MODE ? `<script>window.__sessionData__ = ${JSON.stringify(data)}</script>` : ''}
${TEST_MODE ? `<script>
function showSession(id) {
  const s = window.__sessionData__.sessions.find(x => x.id === id)
  if (!s) return
  document.querySelectorAll('.session-item').forEach(el => el.classList.remove('active'))
  event.target.closest('.session-item')?.classList.add('active')
  document.getElementById('chatTitle').textContent = s.title
  document.getElementById('chatInfo').textContent = s.id + ' · ' + s.time
  document.querySelector('.stats-mini').innerHTML = '<span>总消耗: ' + s.total + ' | 缓存: ' + s.cached + ' | 节省: ' + s.savedPercent + '%</span><span>' + s.history.filter(h => h.role === 'user').length + '轮对话</span>'
  const msgs = s.history.map(h => '<div class="msg ' + h.role + '"><div class="avatar">' + (h.role === 'user' ? '👤' : '🤖') + '</div><div class="content">' + String(h.content).replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/\n/g, '<br>') + '</div></div>').join('')
  document.querySelector('.chat-content').innerHTML = msgs
}</script>` : ''}
</body>
</html>`
  
writeFileSync('../对话记录_查看器.html', html)
  console.log('已生成HTML查看器')
}

function generateTestHtml() {
  // 从JSON读取真实数据
  let data
  try {
    data = JSON.parse(readFileSync('../对话数据.json', 'utf-8'))
  } catch {
    data = {
      sessions: [{
        id: 'test',
        time: new Date().toLocaleString('zh-CN'),
        title: '测试',
        preview: '无数据',
        total: 0, cached: 0, savedPercent: 0,
        history: []
      }],
      currentSession: 'test'
    }
  }
  
  generateHtml(data)
  console.log('测试HTML已生成')
}

main().catch(console.error)