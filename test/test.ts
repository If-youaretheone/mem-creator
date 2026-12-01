// 测试HTML模板渲染（不调用大模型）
import { TokenTracker } from './TokenTracker'
import { writeFileSync } from 'fs'

// 模拟多个会话
const sessions = [
  {
    id: 'session_001',
    time: '2026/5/4 10:30',
    preview: '帮我写一个todo list网页',
    history: [
      { role: 'user', content: '帮我写一个todo list网页' },
      { role: 'assistant', content: '我来帮你生成一个Todo List网页...\n\n```html\n<!DOCTYPE html>\n<html>\n<head>\n<title>Todo</title>\n</head>\n<body>\n<h1>TODO</h1>\n</body>\n</html>\n```' },
      { role: 'user', content: '加个删除功能' },
      { role: 'assistant', content: '好的，添加了`delete`函数和删除按钮。' },
    ]
  },
  {
    id: 'session_002', 
    time: '2026/5/4 09:15',
    preview: 'Python数据分析',
    history: [
      { role: 'user', content: '用pandas分析这个csv' },
      { role: 'assistant', content: '我来用pandas帮你分析...' },
    ]
  },
  {
    id: 'session_003',
    time: '2026/5/3 16:20',
    preview: '写个算法',
    history: [
      { role: 'user', content: '写一个快速排序' },
      { role: 'assistant', content: 'def quick_sort(arr):...' },
    ]
  }
]

function renderHistory(history) {
  let html = ''
  for (const h of history) {
    const isUser = h.role === 'user'
    const avatar = isUser ? '👤' : '🤖'
    let content = h.content
    const codeBlocks: string[] = []
    content = content.replace(/```(\w+)?\n([\s\S]*?)```/g, (match) => {
      const code = match.slice(7 + (match[3] === '\n' ? 1 : 0), -4).replace(/</g, '&lt;').replace(/>/g, '&gt;')
      codeBlocks.push('<pre><code>' + code + '</code></pre>')
      return `__CB_${codeBlocks.length - 1}__`
    })
    content = content.replace(/`([^`]+)`/g, '<code>$1</code>')
    for (let i = 0; i < codeBlocks.length; i++) content = content.replace(`__CB_${i}__`, codeBlocks[i])
    html += `<div class="msg ${h.role}"><div class="avatar">${avatar}</div><div class="content">${content}</div></div>`
  }
  return html
}

const currentSession = sessions[0]
const summary = { total: 200, byType: { cache: 200 } }
const saved = Math.round(summary.byType.cache / summary.total * 100)

const template = `<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>对话记录</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f0f0f0; height: 100vh; display: flex; }
    
    /* 左侧会话列表 */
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
    
    /* 右侧聊天区 */
    .main { flex: 1; display: flex; flex-direction: column; }
    .chat-header { padding: 16px 24px; background: white; border-bottom: 1px solid #e5e5e5; display: flex; justify-content: space-between; align-items: center; }
    .chat-title { font-size: 16px; font-weight: 600; color: #333; }
    .chat-info { font-size: 12px; color: #999; }
    .stats-mini { display: flex; gap: 16px; }
    .stats-mini span { font-size: 12px; color: #666; }
    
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
    .content pre { background: #1e1e1e; color: #d4d4d4; padding: 12px; border-radius: 8px; overflow-x: auto; margin: 8px 0; font-size: 12px; }
  </style>
</head>
<body>
  <!-- 左侧会话 -->
  <div class="sidebar">
    <div class="sidebar-header">
      <h2>对话记录</h2>
    </div>
    <div class="session-list">
{{sessions}}
    </div>
  </div>
  
  <!-- 右侧聊天 -->
  <div class="main">
    <div class="chat-header">
      <div>
        <div class="chat-title">{{title}}</div>
        <div class="chat-info">{{id}} · {{time}}</div>
      </div>
      <div class="stats-mini">
        <span>消耗: {{total}}</span>
        <span>缓存: {{cached}}</span>
        <span>节省: {{saved}}%</span>
      </div>
    </div>
    <div class="chat-body">
      <div class="chat-content">
{{messages}}
      </div>
    </div>
  </div>
</body>
</html>`

// 渲染会话列表
let sessionsHtml = ''
for (let i = 0; i < sessions.length; i++) {
  const s = sessions[i]
  const active = s.id === currentSession.id ? 'active' : ''
  sessionsHtml += `<div class="session-item ${active}">
    <div class="session-title">对话 ${i + 1}</div>
    <div class="session-time">${s.time}</div>
    <div class="session-preview">${s.preview}</div>
  </div>`
}

// 渲染消息
const messages = renderHistory(currentSession.history)

// 替换
const html = template
  .replace('{{sessions}}', sessionsHtml)
  .replace('{{title}}', '对话 1')
  .replace('{{id}}', currentSession.id)
  .replace('{{time}}', currentSession.time)
  .replace('{{total}}', String(summary.total))
  .replace('{{cached}}', String(summary.byType.cache))
  .replace('{{saved}}', String(saved))
  .replace('{{messages}}', messages)

writeFileSync('./对话记录.html', html)
console.log('已保存到: 对话记录.html')