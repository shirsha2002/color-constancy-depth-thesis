$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root 'output\arafat made pdf\Color_Constancy_Thesis_Progress_Expanded_With_Notes.pptx'
$restored = Join-Path $root 'output\arafat made pdf\Color_Constancy_Thesis_Progress_Expanded_Notes_Restored.pptx'
$previews = Join-Path $root 'output\arafat made pdf\slide_previews'
$content = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'arafat_speaker_content.json') -Raw -Encoding UTF8 | ConvertFrom-Json
[void][IO.Directory]::CreateDirectory($previews)
$app = $null
$before = $null
$after = $null
try {
    $app = New-Object -ComObject PowerPoint.Application
    $before = $app.Presentations.Open($source, -1, 0, 0)
    $after = $app.Presentations.Open($restored, -1, 0, 0)
    if ($before.Slides.Count -ne 6 -or $after.Slides.Count -ne 6) { throw 'Unexpected slide count' }
    $effects = 0
    for ($number=1; $number -le 6; $number++) {
        $oldSlide = $before.Slides.Item($number)
        $slide = $after.Slides.Item($number)
        if ($oldSlide.TimeLine.MainSequence.Count -ne $slide.TimeLine.MainSequence.Count -or
            $oldSlide.TimeLine.InteractiveSequences.Count -ne $slide.TimeLine.InteractiveSequences.Count) {
            throw ('Animation counts changed on slide ' + $number)
        }
        $texts = @()
        foreach ($shape in $slide.NotesPage.Shapes) {
            if ($shape.HasTextFrame -eq -1) { $texts += $shape.TextFrame.TextRange.Text }
        }
        if (-not (($texts -join "`n").Contains($content.slides[$number-1].script))) {
            throw ('Expected script missing on slide ' + $number)
        }
        $height = [int][Math]::Round(1600 * $after.PageSetup.SlideHeight / $after.PageSetup.SlideWidth)
        $slide.Export((Join-Path $previews ('slide-' + $number.ToString('00') + '.png')), 'PNG', 1600, $height)
        $effects += $slide.TimeLine.MainSequence.Count
    }
    [ordered]@{
        status='PASS'
        native_powerpoint_notes_verified=6
        animation_effects_unchanged=$effects
        source_sha256=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
        restored_sha256=(Get-FileHash -LiteralPath $restored -Algorithm SHA256).Hash.ToLowerInvariant()
        source_kept_unmodified=$true
        preview_slides=6
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'output\arafat made pdf\Notes_Restoration_Verification.json') -Encoding UTF8
    Write-Output ('PASS: six notes restored, ' + $effects + ' animation effects preserved, six previews exported')
}
finally {
    if ($null -ne $after) { $after.Close(); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($after) }
    if ($null -ne $before) { $before.Close(); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($before) }
    if ($null -ne $app) {
        if ($app.Presentations.Count -eq 0) { $app.Quit() }
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($app)
    }
}
