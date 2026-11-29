param(
    [Parameter(Mandatory=$true)][string]$Deck,
    [Parameter(Mandatory=$true)][string]$Destination
)
$ErrorActionPreference = 'Stop'
$deckPath = (Resolve-Path -LiteralPath $Deck).Path
[void][System.IO.Directory]::CreateDirectory($Destination)
$renderDirectory = (Resolve-Path -LiteralPath $Destination).Path
$powerPoint = $null
$presentation = $null
try {
    $powerPoint = New-Object -ComObject PowerPoint.Application
    $presentation = $powerPoint.Presentations.Open($deckPath, -1, 0, 0)
    $width = [double]$presentation.PageSetup.SlideWidth
    $height = [double]$presentation.PageSetup.SlideHeight
    $pixelWidth = 1600
    $pixelHeight = [int][Math]::Round($pixelWidth * $height / $width)
    $slides = @()
    for ($number = 1; $number -le $presentation.Slides.Count; $number++) {
        $slide = $presentation.Slides.Item($number)
        $target = Join-Path $renderDirectory ('slide-' + $number + '.png')
        $slide.Export($target, 'PNG', $pixelWidth, $pixelHeight)
        $slides += [ordered]@{
            slide = $number
            path = $target
            main_effects = $slide.TimeLine.MainSequence.Count
            interactive_sequences = $slide.TimeLine.InteractiveSequences.Count
            notes_placeholders = $slide.NotesPage.Shapes.Placeholders.Count
        }
        Write-Output ('Rendered slide ' + $number)
    }
    [ordered]@{
        renderer = 'Microsoft PowerPoint'
        source = $deckPath
        width_points = $width
        height_points = $height
        slides = $slides
    } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $renderDirectory 'render.json') -Encoding UTF8
}
finally {
    if ($null -ne $presentation) {
        $presentation.Close()
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($presentation)
    }
    if ($null -ne $powerPoint) {
        if ($powerPoint.Presentations.Count -eq 0) { $powerPoint.Quit() }
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)
    }
}
