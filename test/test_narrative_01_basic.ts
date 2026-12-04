// 测试：集成NarrativeCore完整流程
// 测试目标：验证记忆模块核心功能

import { NarrativeCore } from '../NarrativeCore'
import { LLMClient } from '../LLMClient'
import { TokenTracker } from '../TokenTracker'
import { readFileSync, existsSync } from 'fs'
import { resolve } from 'path'

const CONFIG = {
  base_url: 'https://api.deepseek.com',
  model: 'deepseek-v4-flash',
}

async function main() {
  console.log('=== 测试1: 初始化 NarrativeCore ===')
  
  // 加载配置（从src目录）
  const config: any = {}
  const configPath = resolve(__dirname, '../config.toml')
  console.log('尝试加载配置:', configPath)
  if (existsSync(configPath)) {
    const tomlContent = readFileSync(configPath, 'utf-8')
    for (const line of tomlContent.split('\n')) {
      const trimmed = line.trim()
      if (!trimmed || trimmed.startsWith('#')) continue
      if (trimmed.startsWith('[')) continue
      if (trimmed.includes('=')) {
        const [key, value] = trimmed.split('=').map(s => s.trim())
        config[key] = value.replace(/^["']|["']$/g, '')
      }
    }
    console.log('配置加载成功')
  } else {
    console.log('警告: 未找到config.toml，使用环境变量')
    config.OPENAI_API_KEY = process.env.OPENAI_API_KEY
  }
  
  const llm = new LLMClient({
    api_key: config.OPENAI_API_KEY,
    base_url: CONFIG.base_url,
    model: CONFIG.model,
    max_tokens: 500
  })
  
  // 测试直接调用LLM
  console.log('测试直接调用LLM...')
  const testResult = await llm.chat([
    { role: 'user', content: 'say hello' }
  ])
  console.log('LLM返回:', testResult.content.slice(0, 50))
  console.log('Token使用:', testResult.usage)
  
  const tracker = new TokenTracker('test_session_' + Date.now())
  
  // 创建一个包装的LLM来调试
  const debugLlm = {
    chat: async (msgs: any[]) => {
      console.log('>>> LLM被调用! msgs数量:', msgs.length)
      const result = await llm.chat(msgs)
      console.log('>>> LLM返回, tokens:', result.usage?.tokens)
      return result
    }
  }
  
  const narrative = new NarrativeCore()
  narrative.setLLMClient(debugLlm as any)
  
  console.log('LLM client set:', !!llm)
  console.log('初始化完成')
  console.log('')
  
  // 测试2: 单次对话（不触发压缩）
  console.log('=== 测试2: 单次对话（检查prepareForLLMCall注入）===')
  
  const msg1 = '帮我写一个TODO list网页'
  console.log('调用onMessage...')
  console.log('narrative.llm存在?', !!narrative)
  const result1 = await narrative.onMessage(msg1)
  console.log('返回result:', result1)
  console.log('onMessage返回:', result1?.type)
  
  console.log('用户:', msg1)
  console.log('AI回复前100字:', result1?.type === 'normal' ? result1.narrative?.slice(0, 100) : 'N/A')
  console.log('触发压缩:', result1?.compression?.shouldTrigger)
  console.log('context使用率:', result1?.compression?.percentUsed)
  
  console.log('')
  
  // 测试3: 第二次对话
  console.log('=== 测试3: 第二次对话 ===')
  const msg2 = '加个删除功能'
  const result2 = await narrative.onMessage(msg2)
  console.log('用户:', msg2)
  console.log('触发压缩:', result2?.compression?.shouldTrigger)
  
  console.log('')
  
  // 测试4: 第三次对话
  console.log('=== 测试4: 第三次对话 ===')
  const msg3 = '再加个统计完成数'
  const result3 = await narrative.onMessage(msg3)
  console.log('用户:', msg3)
  console.log('触发压缩:', result3?.compression?.shouldTrigger)
  
  console.log('')
  
  // 测试5: 打印token统计（此时应该没有触发压缩）
  console.log('=== 测试5: Token统计 ===')
  const internalTracker = narrative.getTokenTracker()
  internalTracker.log()
  internalTracker.saveToFile('../logs')
  
  console.log('')
  console.log('测试完成！')
  console.log('注：要触发压缩需要在LLM调用中累积足够多的上下文')
}

main().catch(console.error)
