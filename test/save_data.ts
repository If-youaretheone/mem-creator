// 保存对话数据为 JSON（可被 HTML 读取）
import { writeFileSync } from 'fs'

const data = {
  sessions: [
    {
      id: 'session_001',
      time: '2026/5/4 10:30',
      title: '对话 1',
      preview: 'todo list网页',
      total: 200,
      cached: 200,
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
      title: '对话 2',
      preview: 'Python数据分析',
      total: 150,
      cached: 100,
      history: [
        { role: 'user', content: '用pandas分析这个csv' },
        { role: 'assistant', content: '我来用pandas帮你分析...' },
      ]
    }
  ],
  currentSession: 'session_001'
}

writeFileSync('./对话数据.json', JSON.stringify(data, null, 2))
console.log('已保存到: 对话数据.json')