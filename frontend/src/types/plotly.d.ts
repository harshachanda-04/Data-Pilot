declare module 'plotly.js-dist-min' {
  namespace Plotly {
    type Data = Record<string, unknown>
    type Layout = Record<string, unknown>
    function react(
      root: HTMLElement,
      data: Data[],
      layout?: Partial<Layout>,
      config?: Record<string, unknown>,
    ): Promise<HTMLElement>
    function purge(root: HTMLElement): void
    namespace Plots {
      function resize(root: HTMLElement): void
    }
  }
  export default Plotly
}
