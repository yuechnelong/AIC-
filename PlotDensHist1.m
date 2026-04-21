classdef PlotDensHist1
    properties
        XData;       % x数据
        YData;       % y数据
        FillColor;   % 填充颜色
        FaceAlpha;   % 透明度数
        HFig;        % 图形句柄
    end
    methods
        function obj  = PlotDensHist1(sHdl)
            % 设置默认参数
            obj.XData = get(sHdl, 'XData');
            obj.YData = get(sHdl, 'YData');
            obj.FillColor = get(sHdl, 'CData');
            obj.FaceAlpha = get(sHdl, 'MarkerFaceAlpha') * 0.4;

            obj.HFig = gcf;
        end
        function plotDensHist1(obj)
            hFig = obj.HFig;  % 获取当前figure的句柄
            axesPositions = {[0.07, 0.12, 0.65, 0.60],...   % 主图
                [0.07, 0.12, 0.65, 0.60],...               % 与主图重合
                [0.07, 0.76, 0.65, 0.2],...                % 顶部区域
                [0.76, 0.12, 0.2, 0.60]};                 % 右侧区域
            axObj = findall(hFig, 'Type', 'axes');
            hFig.Position = [200 200 691 450];
            axesCount = length(axObj);
            if axesCount == 1
                ax = gca;
                ax.Box = 'on';
                ax.Position = axesPositions{1};
                topAxes = axes('position', axesPositions{3});
                rightAxes = axes('position', axesPositions{4});
            end
            % 遍历所有 Axes 对象
            for i = 1:length(axObj)
                ax = axObj(i);  % 获取当前 Axes 对象
                pos = get(ax, 'Position');  % 获取当前 Axes 对象的 Position 属性

                % 检查 Position 是否匹配
                if sum(abs(pos - axesPositions{1})) < 1e-6
                    mainAxes = ax;
                elseif  sum(abs(pos - axesPositions{3})) < 1e-6
                    topAxes = ax;
                elseif sum(abs(pos - axesPositions{4})) < 1e-6
                    rightAxes = ax;
                end
            end
            xi = obj.XData;
            yi = obj.YData;
            nbins = round(length(xi) / 4);
            % 这里绘制到topAxes
            if ~isempty(topAxes)
                axes(topAxes);
                hold on;
                histogram(topAxes, xi, nbins, 'FaceColor', obj.FillColor, ...
                    'EdgeColor', obj.FillColor, 'FaceAlpha', obj.FaceAlpha, 'LineWidth', 0.5)
                topAxes.YDir = 'normal';
                topAxes.XMinorTick = 'on';
                topAxes.YMinorTick = 'on';
                topAxes.TickDir = 'out';
                topAxes.TickLength = [.011 .01];
                topAxes.XTickLabel = {};
                topAxes.Visible = 'on';
                topAxes.Box = 'off';
                topAxes.LineWidth = 1.1;
                topAxes.FontSize = 12;
                topAxes.FontName = 'Times New Roman';
                topAxes.XLim = ax.XLim;
                topAxes.Box = 'off';
            end

            % 这里绘制到rightAxes
            if ~isempty(rightAxes)
                axes(rightAxes);
                hold on;
                histogram(rightAxes, yi, nbins, 'FaceColor', obj.FillColor, 'Orientation', 'horizontal', ...
                    'EdgeColor', obj.FillColor, 'FaceAlpha', obj.FaceAlpha, 'LineWidth', 0.5)
                rightAxes.YDir = 'normal';
                rightAxes.XMinorTick = 'on';
                rightAxes.YMinorTick = 'on';
                rightAxes.TickDir = 'out';
                rightAxes.TickLength = [.011 .01];
                rightAxes.YTickLabel = {};
                rightAxes.Visible = 'on';
                rightAxes.Box = 'off';
                rightAxes.LineWidth = 1.1;
                rightAxes.FontSize = 12;
                rightAxes.FontName = 'Times New Roman';
                rightAxes.XLim = topAxes.YLim;
                rightAxes.YLim = ax.YLim;
                rightAxes.Box = 'off';
            end
            % 绑定X Y
            linkaxes([mainAxes, rightAxes], 'y')
            linkaxes([mainAxes, topAxes], 'x')
        end
    end
end