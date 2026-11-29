$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$projectRoot = Split-Path -Parent $PSScriptRoot
$docPath = Join-Path $projectRoot 'output\arafat made pdf\Color_Constancy_Thesis_Progress_Speaking_Script_Expanded.docx'
$renderPath = Join-Path $PSScriptRoot '.build\arafat_revision\word_native'
[void][IO.Directory]::CreateDirectory($renderPath)
$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $document = $word.Documents.Open($docPath, $false, $true)
    $document.ActiveWindow.View.Type = 3
    $document.ActiveWindow.View.DisplayPageBoundaries = $true
    $document.ActiveWindow.View.Zoom.Percentage = 100
    $document.Repaginate()
    $pageCount = $document.ComputeStatistics(2)
    $pages = @()
    for ($number = 1; $number -le $pageCount; $number++) {
        $range = $document.GoTo(1, 1, $number)
        $range.Select()
        $document.ActiveWindow.ScrollIntoView($range, $true)
        $word.ScreenRefresh()
        [byte[]]$bits = $document.ActiveWindow.Panes.Item(1).Pages.Item($number).EnhMetaFileBits
        $emfPath = Join-Path $renderPath ('page-' + $number + '.emf')
        $pngPath = Join-Path $renderPath ('page-' + $number + '.png')
        [IO.File]::WriteAllBytes($emfPath, $bits)
        $stream = New-Object IO.MemoryStream(,$bits)
        $image = [Drawing.Image]::FromStream($stream)
        $pixelWidth = 1700
        $pixelHeight = [int][Math]::Round($pixelWidth * $document.PageSetup.PageHeight / $document.PageSetup.PageWidth)
        $bitmap = New-Object Drawing.Bitmap($pixelWidth, $pixelHeight)
        $bitmap.SetResolution(200, 200)
        $graphics = [Drawing.Graphics]::FromImage($bitmap)
        $graphics.Clear([Drawing.Color]::White)
        $graphics.InterpolationMode = [Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $graphics.DrawImage($image, 0, 0, $pixelWidth, $pixelHeight)
        $bitmap.Save($pngPath, [Drawing.Imaging.ImageFormat]::Png)
        $graphics.Dispose()
        $bitmap.Dispose()
        $image.Dispose()
        $stream.Dispose()
        $pages += [ordered]@{page=$number; path=$pngPath}
        Write-Output ('Rendered Word page ' + $number)
    }
    [ordered]@{
        renderer = 'Microsoft Word native page Enhanced Metafile'
        fallback_reason = 'Packaged render_docx.py could not find LibreOffice on Windows'
        pages = $pageCount
        images = $pages
        source_sha256 = (Get-FileHash -LiteralPath $docPath -Algorithm SHA256).Hash.ToLowerInvariant()
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $renderPath 'render.json') -Encoding UTF8
}
finally {
    if ($null -ne $document) {
        $document.Close(0)
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($document)
    }
    if ($null -ne $word) {
        if ($word.Documents.Count -eq 0) { $word.Quit() }
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($word)
    }
}
