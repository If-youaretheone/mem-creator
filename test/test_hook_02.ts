// 测试 Hook 配置化 + 动态卸载

import { HookManager, createHookManager, HookType, HookContext, TaskSwitchHook } from '../src/hooks'

async function test() {
  console.log('=== 测试 Hook 配置化 & 动态卸载 ===\n')

  // 1. 测试启用 hook
  console.log('1. 启用 task_switch hook:')
  const manager1 = createHookManager({ task_switch: true })
  console.log(`   hook数: ${manager1.getHookCount()}`)
  const list1 = manager1.listHooks()
  for (const { type, hooks } of list1) {
    console.log(`   ${type}: ${hooks.map(h => h.id).join(', ')}`)
  }

  // 2. 触发 hook
  const ctx: HookContext = {
    type: 'task_switch',
    data: {
      oldTask: 'Python计算器',
      newTask: '数据分析',
      history: [
        { role: 'user', content: '写个计算器' },
        { role: 'assistant', content: '好的' },
        { role: 'user', content: '加个乘方' },
        { role: 'assistant', content: '好的' }
      ],
      compressionNeeded: true
    }
  }
  const results = await manager1.trigger('task_switch', ctx)
  console.log('\n2. 触发 task_switch:')
  if (results[0]?.action === 'modify') {
    console.log('   ✓ 捕获到任务切换，询问是否压缩')
  }

  // 3. 测试禁用 hook
  console.log('\n3. 禁用 task_switch hook:')
  const manager2 = createHookManager({ task_switch: false })
  console.log(`   hook数: ${manager2.getHookCount()}`)

  const results2 = await manager2.trigger('task_switch', ctx)
  console.log('   触发 task_switch:')
  console.log(`   结果数: ${results2.length} (应为0，表示无hook响应)`)

  // 4. 测试动态卸载
  console.log('\n4. 测试动态卸载:')
  const manager3 = createHookManager({ task_switch: true })
  console.log(`   卸载前 hook数: ${manager3.getHookCount()}`)
  
  manager3.unregister('TaskSwitchHook')
  console.log(`   卸载后 hook数: ${manager3.getHookCount()}`)
  
  const results3 = await manager3.trigger('task_switch', ctx)
  console.log(`   卸载后触发结果数: ${results3.length}`)

  console.log('\n=== 测试完成 ===')
}

test().catch(console.error)