// 测试 Hook 循环检测 (快慢指针)

import { HookManager, HookType, HookContext, HookAction, IHook, HookResult } from '../src/hooks'

class SelfLoopHook implements IHook {
  id = 'SelfLoopHook'
  type: HookType = 'before_compress'
  priority = 50

  execute(ctx: HookContext): HookResult {
    console.log('  [SelfLoopHook] 执行')
    return {
      action: HookAction.Continue,
      triggerNext: [{ type: 'before_compress' }]  // 自己触发自己
    }
  }
}

class ABLoopHook implements IHook {
  id = 'ABLoopHook'
  type: HookType = 'task_switch'
  priority = 50

  execute(ctx: HookContext): HookResult {
    console.log('  [ABLoopHook(task_switch)] 执行')
    return {
      action: HookAction.Continue,
      triggerNext: [{ type: 'before_compress' }]
    }
  }
}

class ABCircleHook implements IHook {
  id = 'ABCircleHook'
  type: HookType = 'before_compress'
  priority = 50

  execute(ctx: HookContext): HookResult {
    console.log('  [ABCircleHook(before_compress)] 执行')
    return {
      action: HookAction.Continue,
      triggerNext: [{ type: 'after_compress' }]
    }
  }
}

class CircleEndHook implements IHook {
  id = 'CircleEndHook'
  type: HookType = 'after_compress'
  priority = 50

  execute(ctx: HookContext): HookResult {
    console.log('  [CircleEndHook(after_compress)] 执行')
    return {
      action: HookAction.Continue,
      triggerNext: [{ type: 'task_switch' }]  // 形成环: task_switch → before_compress → after_compress → task_switch
    }
  }
}

async function test() {
  console.log('=== 测试 Hook 循环检测 (快慢指针) ===\n')

  console.log('1. 自环检测 (before_compress → before_compress):')
  const m1 = new HookManager()
  m1.register(new SelfLoopHook())
  await m1.trigger('before_compress', { type: 'before_compress', data: {} })

  console.log('\n2. 多节点环检测:')
  const m2 = new HookManager()
  m2.register(new ABLoopHook())
  m2.register(new ABCircleHook())
  m2.register(new CircleEndHook())
  await m2.trigger('task_switch', { type: 'task_switch', data: {} })

  console.log('\n=== 测试完成 ===')
}

test().catch(console.error)