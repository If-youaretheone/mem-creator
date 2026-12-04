// 测试 Hook 链式触发

import { HookManager, HookType, HookContext, HookAction, IHook, HookResult, TriggerNext } from '../src/hooks'

class BeforeCompressHook implements IHook {
  id = 'BeforeCompressHook'
  type: HookType = 'before_compress'
  priority = 50

  execute(ctx: HookContext): HookResult {
    console.log('  [BeforeCompressHook] 执行')
    return {
      action: HookAction.Continue,
      message: '准备压缩',
      triggerNext: [{ type: 'after_compress' }]
    }
  }
}

class AfterCompressHook implements IHook {
  id = 'AfterCompressHook'
  type: HookType = 'after_compress'
  priority = 50

  execute(ctx: HookContext): HookResult {
    console.log('  [AfterCompressHook] 执行')
    return { action: HookAction.Continue, message: '压缩完成' }
  }
}

class NoNextHook implements IHook {
  id = 'NoNextHook'
  type: HookType = 'task_switch'
  priority = 50

  execute(ctx: HookContext): HookResult {
    console.log('  [NoNextHook] 执行，无链式触发')
    return { action: HookAction.Continue, message: '无下一步' }
  }
}

async function test() {
  console.log('=== 测试 Hook 链式触发 ===\n')

  const manager = new HookManager()
  manager.register(new BeforeCompressHook())
  manager.register(new AfterCompressHook())
  manager.register(new NoNextHook())

  console.log('1. 触发 task_switch (无链式):')
  const ctx1: HookContext = {
    type: 'task_switch',
    data: { oldTask: 'A', newTask: 'B' }
  }
  await manager.trigger('task_switch', ctx1)

  console.log('\n2. 触发 before_compress (有链式):')
  const ctx2: HookContext = {
    type: 'before_compress',
    data: { task: '计算器' }
  }
  await manager.trigger('before_compress', ctx2)

  console.log('\n3. 测试条件触发:')
  const manager2 = new HookManager()
  manager2.register(new BeforeCompressHook())
  manager2.register(new AfterCompressHook())

  const conditionalNext: TriggerNext[] = [
    { 
      type: 'after_compress', 
      condition: (ctx, result) => result.message === '准备压缩' 
    }
  ]
  
  const conditionalResult: HookResult = {
    action: HookAction.Continue,
    triggerNext: conditionalNext
  }
  
  console.log('  条件满足，触发链式:')
  await manager2.trigger('before_compress', ctx2)

  console.log('\n=== 测试完成 ===')
}

test().catch(console.error)