// 测试：SessionManager串联流程
// Mock模式：从模拟对话开始，确认流程跑通后再换真实LLM

import { SessionManager } from '../src/SessionManager'

async function main() {
  console.log('=== 测试：SessionManager 串联流程 ===\n')
  
  const sm = new SessionManager({ mockMode: true })
  
  console.log('1. 创建session')
  await sm.createSession('测试会话')
  
  console.log('\n2. 模拟添加对话')
  const responses = [
    'say hello',
    '用Python写一个简单的计算器',
    '加个乘方功能',
  ]
  
  for (const msg of responses) {
    const reply = await sm.addMessage(msg)
    console.log(`   回复: ${reply.slice(0, 30)}...\n`)
  }
  
  console.log('\n3. 查看统计')
  sm.logStats()
  
  console.log('\n4. 当前session')
  const session = sm.getSession()
  console.log('   ID:', session?.id)
  console.log('   对话轮数:', session?.history.length / 2)
  console.log('   total tokens:', session?.total)
  console.log('   cached tokens:', session?.cached)
  console.log('   节省:', session?.savedPercent, '%')
  
  console.log('\n=== 测试完成 ===')
}

main().catch(console.error)