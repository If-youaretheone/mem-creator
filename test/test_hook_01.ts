// 测试 Hook 体系

import { HookManager, createDefaultHookManager, HookType, HookContext, TaskSwitchHook, HookAction } from '../src/hooks'

async function test() {
  console.log('=== 测试 Hook 体系 ===\n')

  // 1. 测试基本注册
  const manager = new HookManager()
  console.log('1. HookManager 创建成功')

  // 2. 注册TaskSwitchHook
  manager.register(new TaskSwitchHook())
  console.log(`2. 注册TaskSwitchHook, 当前hook数: ${manager.getHookCount()}`)

  // 3. 测试触发 - 任务切换场景
  const ctx1: HookContext = {
    type: 'task_switch',
    data: {
      oldTask: 'Python计算器',
      newTask: '数据分析',
      history: [
        { role: 'user', content: '写个计算器' },
        { role: 'assistant', content: '好的' },
        { role: 'user', content: '加个乘方' },
        { role: 'assistant', content: '好的' },
        { role: 'user', content: '加个开方' },
        { role: 'assistant', content: '好的' }
      ],
      compressionNeeded: true
    }
  }

  const results1 = await manager.trigger('task_switch', ctx1)
  console.log('3. 触发task_switch(任务切换):')
  if (results1.length > 0) {
    const r = results1[0]
    console.log(`   action: ${r.action}`)
    console.log(`   message: ${r.message}`)
    console.log(`   modifyData: ${JSON.stringify(r.modifyData)}`)
  } else {
    console.log('   无hook响应')
  }

  // 4. 测试触发 - 同任务场景
  const ctx2: HookContext = {
    type: 'task_switch',
    data: {
      oldTask: 'Python计算器',
      newTask: 'Python计算器',  // 同任务
      history: [{ role: 'user', content: '继续' }],
      compressionNeeded: false
    }
  }

  const results2 = await manager.trigger('task_switch', ctx2)
  console.log('\n4. 触发task_switch(同任务):')
  console.log(`   结果数: ${results2.length}`)

  // 5. 测试createDefaultHookManager
  const defaultManager = createDefaultHookManager()
  console.log(`\n5. createDefaultHookManager, hook数: ${defaultManager.getHookCount()}`)

  // 列出hooks
  const hookList = defaultManager.listHooks()
  console.log('\n6. 已注册hooks:')
  for (const { type, hooks } of hookList) {
    console.log(`   ${type}: ${hooks.map(h => h.id).join(', ')}`)
  }

  console.log('\n=== 测试完成 ===')
}

test().catch(console.error)