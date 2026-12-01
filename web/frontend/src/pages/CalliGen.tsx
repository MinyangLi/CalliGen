import { useState, useRef, useCallback } from 'react'
import DrawingCanvas from '../components/DrawingCanvas'
import PreviewPanel from '../components/PreviewPanel'
import Toolbar from '../components/Toolbar'

// 🆕 定义类型
type CanvasMethods = {
  getCanvasImage: (includeReference?: boolean) => Promise<string | null>;
  getCompositeImage: () => Promise<string | null>;
  loadImage: (url: string) => Promise<void>;
}

const CalliGen = () => {
  const [canvasData, setCanvasData] = useState<string | null>(null)
  const [generatedImage, setGeneratedImage] = useState<string | null>(null)
  const [generatedStyle, setGeneratedStyle] = useState<string | null>(null)
  const [isGenerating, setIsGenerating] = useState(false)
  const [errorMessage, setErrorMessage] = useState('')
  const [currentTool, setCurrentTool] = useState('brush')
  const [, setMode] = useState<'draw' | 'bg'>('draw')
  
  // 🆕 使用类型别名，明确指定可为null
  const drawingCanvasRef = useRef<CanvasMethods | null>(null);

  // 🆕 添加调试 - 监听状态变化
  console.log('🔍 CalliGen 状态:', {
    canvasData: canvasData ? `有数据 (${canvasData.length} 字符)` : '无数据',
    hasContent: !!canvasData,
    currentTool,
    isGenerating
  });

  // 🆕 修改AI生成函数
  const handleGenerateFont = async (style: string) => {
    console.log('🚀 handleGenerateFont 被调用！风格:', style);
    
    if (!canvasData && !drawingCanvasRef.current) {
      console.warn('❌ 没有画布数据且没有canvas引用')
      return
    }

    setIsGenerating(true)
    setGeneratedImage(null)
    setGeneratedStyle(null)
    setErrorMessage('')
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 90000)
    
    try {
      console.log('开始AI生成，风格:', style)
      console.log('当前工具:', currentTool)
      
      // 🎯 关键修改：根据工具选择不同的图片获取方式
      let imageToSend: string | null = null;
      
      if (currentTool === 'template') {
        console.log('Template模式：合并reference layers + drawing canvas')
        // Template模式：获取合并后的图片
        imageToSend = await drawingCanvasRef.current?.getCompositeImage() || null;
      } else {
        console.log('其他模式：只使用drawing canvas')
        // 其他模式：优先使用canvas方法，fallback到canvasData
        if (drawingCanvasRef.current) {
          imageToSend = await drawingCanvasRef.current.getCanvasImage(false);
        }
        if (!imageToSend) {
          imageToSend = canvasData;
        }
      }
      
      if (!imageToSend) {
        throw new Error('无法获取图片数据');
      }
      
      console.log('发送的图片数据大小:', imageToSend.length);
      
      const response = await fetch('/api/generate-font', {
        method: 'POST',
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          image: imageToSend,
          style: style,
          mode: currentTool === 'template' ? 'template' : 'drawing'
        })
      })

      if (response.ok) {
        const result = await response.json()
        console.log('AI生成成功')
        setGeneratedImage(result.generatedImageUrl)
        setGeneratedStyle(typeof result.style === 'string' ? result.style : style)
      } else {
        const errorData = await response.json()
        console.error('生成失败:', errorData.error)
        setErrorMessage(errorData.error || '生成失败，请重试')
      }
    } catch (error) {
      console.error('AI生成错误:', error)
      setErrorMessage(error instanceof Error && error.name === 'AbortError'
        ? '生成超时，请稍后重试' : '生成失败，请检查连接后重试')
    } finally {
      window.clearTimeout(timeout)
      setIsGenerating(false)
    }
  }

  // 🆕 处理Canvas方法引用
  const handleCanvasMethodsReady = useCallback((methods: CanvasMethods) => {
    console.log('✅ Canvas 方法已就绪');
    drawingCanvasRef.current = methods;
  }, [])

  // 🆕 增强的Canvas变化处理
  const handleCanvasChange = (dataUrl: string) => {
    console.log('🎨 Canvas 数据变化:', dataUrl ? `有数据 (${dataUrl.length} 字符)` : '无数据');
    setCanvasData(dataUrl);
    
  }

  const loadExample = async (name: string) => {
    setCurrentTool('brush')
    setErrorMessage('')
    try {
      await drawingCanvasRef.current?.loadImage(`/api/examples/${encodeURIComponent(name)}`)
    } catch {
      setErrorMessage('示例加载失败，请重试')
    }
  }

  return (
    <div className="flex h-[calc(100vh-4rem)]">
      {/* 左侧工具栏 */}
      <div className="border-r border-gray-200">
        <Toolbar 
          currentTool={currentTool}
          onToolChange={setCurrentTool}
        />
      </div>

      {/* 中间画板区域 */}
      <div className="flex-1 border-r border-gray-200 flex flex-col">
        <div className="px-6 py-4 border-b border-gray-200">
          <div className="flex items-center space-x-4">
            <h2 className="text-3xl font-bold text-gray-900">Sketch</h2>
            <div className="h-8 w-px bg-gray-300"></div>
            <p className="text-gray-600 text-base">Draw your sketch on this panel</p>
            {/* 🆕 显示当前模式 */}
            <span className={`px-2 py-1 text-xs rounded-full ${
              currentTool === 'template' 
                ? 'bg-blue-100 text-blue-800' 
                : 'bg-green-100 text-green-800'
            }`}>
              {currentTool === 'template' ? 'Template Mode' : 'Drawing Mode'}
            </span>
          </div>
        </div>
        
        <div className="px-6 py-2 flex items-center gap-2 text-sm">
          <span className="text-gray-600">载入示例：</span>
          {['永', '水', '书法'].map(name => (
            <button key={name} onClick={() => loadExample(name)} disabled={isGenerating}
              className="px-3 py-1 border rounded-full hover:bg-orange-50 disabled:opacity-50">{name}</button>
          ))}
        </div>
        <div className="flex-1 overflow-auto">
          <DrawingCanvas 
            onCanvasChange={handleCanvasChange} // 🆕 使用增强的处理函数
            currentTool={currentTool}
            onModeChange={setMode}
            onCanvasMethodsReady={handleCanvasMethodsReady}
          />
        </div>
      </div>

      {/* 右侧预览面板 */}
      <div className="w-1/2 flex flex-col">
        <div className="px-6 py-4 border-b border-gray-200">
          <div className="flex items-center space-x-4">
            <h2 className="text-3xl font-bold text-gray-900">CalliGen</h2>
            <div className="h-8 w-px bg-gray-300"></div>
            <p className="text-gray-600 text-base">Get your CalliGen font on this panel</p>
          </div>
        </div>
        
        <div className="flex-1 overflow-auto">
          {errorMessage && <p role="alert" className="mx-6 mt-4 p-3 bg-red-50 text-red-700 rounded">{errorMessage}</p>}
          <PreviewPanel 
            generatedImage={generatedImage} 
            generatedStyle={generatedStyle}
            isGenerating={isGenerating}
            hasContent={!!canvasData || currentTool === 'template'}
            onGenerateFont={(style) => {
              console.log('🎯 PreviewPanel 调用生成函数:', style);
              handleGenerateFont(style);
            }}
          />
        </div>
      </div>
    </div>
  )
}

export default CalliGen
